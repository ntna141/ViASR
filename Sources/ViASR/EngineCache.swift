import Dispatch
import Foundation
import ViASRInference

actor EngineCache {
    private enum State {
        case unloaded
        case loading(SharedWork<Policies>)
        case ready(Policies)

        var policies: Policies? {
            guard case .ready(let policies) = self else { return nil }
            return policies
        }

        func completing(_ work: SharedWork<Policies>, with policies: Policies) -> Self {
            guard case .loading(let current) = self, current === work else { return self }
            return .ready(policies)
        }
    }

    private typealias Resolve = @Sendable () async throws -> Policies

    private enum Request: Sendable {
        case session(UUID, AsyncStream<Resolve>.Continuation)
        case unload(CheckedContinuation<Void, Never>)
        case pressure
    }

    struct Reservation: Sendable {
        private let id = UUID()
        private let cache: EngineCache
        private let pending: AsyncStream<Resolve>

        init(_ cache: EngineCache) {
            self.cache = cache
            let (stream, reply) = AsyncStream<Resolve>.makeStream()
            pending = stream
            cache.requests.yield(.session(id, reply))
        }

        func resolve() async throws -> Policies {
            for await load in pending { return try await load() }
            throw CancellationError()
        }

        func release() async {
            await cache.endUse(id)
        }
    }

    private nonisolated let requests: AsyncStream<Request>.Continuation
    private let idleUnload: Duration?
    private let load: @Sendable () async throws -> Policies
    private var state: State
    private var active = Set<UUID>()
    private var evictWhenIdle = false
    private var timer: Task<Void, Never>?

    init(initial: Policies?, idleUnload: Duration?, load: @escaping @Sendable () async throws -> Policies) {
        let (stream, requests) = AsyncStream<Request>.makeStream()
        self.requests = requests
        state = initial.map(State.ready) ?? .unloaded
        self.idleUnload = idleUnload
        self.load = load
        Task { [weak self] in
            let pressure = DispatchSource.makeMemoryPressureSource(
                eventMask: [.warning, .critical], queue: .global(qos: .utility)
            )
            pressure.setEventHandler { requests.yield(.pressure) }
            pressure.resume()
            defer { pressure.cancel() }
            await self?.scheduleTimer()
            for await request in stream {
                switch request {
                case .session(let id, let reply):
                    await self?.reserve(id, reply)
                    reply.finish()
                case .unload(let reply):
                    await self?.clear()
                    reply.resume()
                case .pressure:
                    await self?.memoryPressure()
                }
            }
        }
    }

    deinit {
        requests.finish()
        timer?.cancel()
    }

    var policies: Policies? { state.policies }

    func unload() async {
        await withCheckedContinuation { requests.yield(.unload($0)) }
    }

    private func reserve(_ id: UUID, _ reply: AsyncStream<Resolve>.Continuation) {
        if case .terminated = reply.yield(beginUse(id)) { endUse(id) }
    }

    private func clear() {
        timer?.cancel()
        timer = nil
        active.removeAll()
        state = .unloaded
        evictWhenIdle = false
    }

    func memoryPressure() {
        if active.isEmpty {
            clear()
        } else {
            evictWhenIdle = true
        }
    }

    func use<T: Sendable>(_ operation: @Sendable (Policies) async throws -> T) async throws -> T {
        try Task.checkCancellation()
        let id = UUID()
        let resolve = beginUse(id)
        defer { endUse(id) }
        let policies = try await resolve()
        try Task.checkCancellation()
        return try await operation(policies)
    }

    private func beginUse(_ id: UUID) -> Resolve {
        active.insert(id)
        timer?.cancel()
        timer = nil
        let work: SharedWork<Policies>
        switch state {
        case .unloaded:
            work = SharedWork()
            state = .loading(work)
        case .loading(let current):
            work = current
        case .ready(let policies):
            return { policies }
        }
        return { try await work.run { try await self.prepare(work, for: id) } }
    }

    private func prepare(_ work: SharedWork<Policies>, for id: UUID) async throws -> Policies {
        if active.contains(id), let policies { return policies }
        let loaded = try await load()
        try Task.checkCancellation()
        state = state.completing(work, with: loaded)
        return loaded
    }

    private func endUse(_ id: UUID) {
        guard active.remove(id) != nil, active.isEmpty else { return }
        if evictWhenIdle || policies == nil {
            clear()
        } else {
            scheduleTimer()
        }
    }

    private func scheduleTimer() {
        guard let idleUnload, active.isEmpty, policies != nil, timer == nil else { return }
        timer = Task(priority: .utility) { [weak self] in
            try? await Task.sleep(for: idleUnload)
            await self?.expire()
        }
    }

    private func expire() {
        guard !Task.isCancelled, active.isEmpty else { return }
        clear()
    }
}
