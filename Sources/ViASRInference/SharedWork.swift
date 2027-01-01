import Foundation

package actor SharedWork<Value: Sendable> {
    private var task: Task<Void, Never>?
    private var waiters = [UUID: CheckedContinuation<Value, Error>]()

    package init() {}

    package func run(_ operation: @escaping @Sendable () async throws -> Value) async throws -> Value {
        while let task, task.isCancelled { await task.value }
        try Task.checkCancellation()
        let id = UUID()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                waiters[id] = continuation
                if task == nil {
                    task = Task {
                        do {
                            finish(.success(try await operation()))
                        } catch {
                            finish(.failure(error))
                        }
                    }
                }
            }
        } onCancel: {
            Task { await self.cancel(id) }
        }
    }

    private func cancel(_ id: UUID) {
        guard let waiter = waiters.removeValue(forKey: id) else { return }
        waiter.resume(throwing: CancellationError())
        if waiters.isEmpty { task?.cancel() }
    }

    private func finish(_ result: Result<Value, Error>) {
        task = nil
        for waiter in waiters.values { waiter.resume(with: result) }
        waiters.removeAll()
    }
}
