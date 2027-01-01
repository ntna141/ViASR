import Dispatch
import Synchronization
import ViASRInference

final class EngineCache: Sendable {
    private struct State {
        var policies: Policies?
        var loading = SharedWork<Policies>()
        var active = 0
        var evictWhenIdle = false
        var timer: Task<Void, Never>?

        mutating func clear() {
            timer?.cancel()
            timer = nil
            policies = nil
            loading = SharedWork()
            evictWhenIdle = false
        }
    }

    private let state: Mutex<State>
    private let idleUnload: Duration?
    private let load: @Sendable () async throws -> Policies
    private let pressure = PressureObserver()

    init(initial: Policies?, idleUnload: Duration?, load: @escaping @Sendable () async throws -> Policies) {
        state = Mutex(State(policies: initial))
        self.idleUnload = idleUnload
        self.load = load
        pressure.start { [weak self] in self?.memoryPressure() }
        if initial != nil { state.withLock { scheduleTimer(&$0) } }
    }

    deinit {
        state.withLock { $0.timer?.cancel() }
    }

    var policies: Policies? { state.withLock { $0.policies } }

    func unload() {
        state.withLock { $0.clear() }
    }

    func memoryPressure() {
        state.withLock { state in
            if state.active == 0 {
                state.clear()
            } else {
                state.evictWhenIdle = true
            }
        }
    }

    func use<T: Sendable>(_ operation: @Sendable (Policies) async throws -> T) async throws -> T {
        try Task.checkCancellation()
        let (cached, loading) = state.withLock { state in
            state.active += 1
            state.timer?.cancel()
            state.timer = nil
            return (state.policies, state.loading)
        }
        defer { endUse() }
        let current: Policies
        if let cached {
            current = cached
        } else {
            current = try await loading.run { [self] in
                if let policies { return policies }
                let loaded = try await load()
                try Task.checkCancellation()
                state.withLock { state in
                    if state.loading === loading { state.policies = loaded }
                }
                return loaded
            }
        }
        try Task.checkCancellation()
        return try await operation(current)
    }

    private func endUse() {
        state.withLock { state in
            state.active -= 1
            guard state.active == 0 else { return }
            if state.evictWhenIdle {
                state.clear()
            } else if state.policies != nil {
                scheduleTimer(&state)
            }
        }
    }

    private func scheduleTimer(_ state: inout State) {
        guard let idleUnload else { return }
        state.timer = Task(priority: .utility) { [weak self] in
            do { try await Task.sleep(for: idleUnload) }
            catch { return }
            self?.state.withLock { state in
                if !Task.isCancelled && state.active == 0 { state.clear() }
            }
        }
    }
}

private final class PressureObserver: @unchecked Sendable {
    private let source = DispatchSource.makeMemoryPressureSource(
        eventMask: [.warning, .critical], queue: .global(qos: .utility)
    )

    func start(_ action: @escaping @Sendable () -> Void) {
        source.setEventHandler(handler: action)
        source.resume()
    }

    deinit { source.cancel() }
}
