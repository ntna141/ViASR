import Testing
@testable import ViASR2B
import ViASRInference

private func makeWindow(offset: Int, count: Int) -> SpeechWindow {
    let start = Duration.seconds(offset) / Engine.sampleRate
    let end = Duration.seconds(offset + count) / Engine.sampleRate
    return SpeechWindow(
        samples: [Float](repeating: 1, count: count)[...],
        range: start..<end,
        key: SliceKey(offset: offset, count: count)
    )
}

@Test func recognitionScheduleTransitions() {
    let first = makeWindow(offset: 0, count: 8192)
    let longer = makeWindow(offset: 0, count: 16384)
    let second = makeWindow(offset: 16384, count: 8192)

    let (previewing, previewEffects) = RecognitionSchedule.transition(
        .idle, .requestPreview(first, draft: [1, 2], isPause: true)
    )
    #expect(previewing == .previewing(first.key))
    #expect(previewEffects == [.startPreview(first, draft: [1, 2], isPause: true)])

    let (ignoredPreview, noEffects) = RecognitionSchedule.transition(
        previewing, .requestPreview(longer, draft: [], isPause: false)
    )
    #expect(ignoredPreview == previewing)
    #expect(noEffects.isEmpty)

    let (staleDone, staleEffects) = RecognitionSchedule.transition(previewing, .previewDone(longer.key))
    #expect(staleDone == previewing)
    #expect(staleEffects.isEmpty)

    let (backToIdle, doneEffects) = RecognitionSchedule.transition(previewing, .previewDone(first.key))
    #expect(backToIdle == .idle)
    #expect(doneEffects == [.schedulePreview])

    let (cachedState, cachedEffects) = RecognitionSchedule.transition(
        .idle, .finalize(first, cachedText: "hello", draft: [1])
    )
    #expect(cachedState == .idle)
    #expect(cachedEffects == [.emitCached(text: "hello", range: first.range)])

    let (adopted, adoptEffects) = RecognitionSchedule.transition(
        .previewing(first.key), .finalize(first, cachedText: nil, draft: [1])
    )
    #expect(adopted == .finalizing(queued: nil))
    #expect(adoptEffects == [.startFinal(first, draft: [1], preview: .adopt)])

    let (cancelled, cancelEffects) = RecognitionSchedule.transition(
        .previewing(first.key), .finalize(longer, cachedText: nil, draft: [1])
    )
    #expect(cancelled == .finalizing(queued: nil))
    #expect(cancelEffects == [.startFinal(longer, draft: [1], preview: .cancel)])

    let (queued, queueEffects) = RecognitionSchedule.transition(
        cancelled, .finalize(second, cachedText: nil, draft: [])
    )
    #expect(queued == .finalizing(queued: second))
    #expect(queueEffects.isEmpty)

    let (dequeued, dequeueEffects) = RecognitionSchedule.transition(queued, .finalDone)
    #expect(dequeued == .finalizing(queued: nil))
    #expect(dequeueEffects == [.startFinal(second, draft: [], preview: .none)])

    let (idleAfterFinal, finalIdleEffects) = RecognitionSchedule.transition(dequeued, .finalDone)
    #expect(idleAfterFinal == .idle)
    #expect(finalIdleEffects == [.schedulePreview])

    let (failed, failEffects) = RecognitionSchedule.transition(queued, .fail)
    #expect(failed == .failed)
    #expect(failEffects == [.cancelAll])

    let (stillFailed, postFailEffects) = RecognitionSchedule.transition(
        failed, .finalize(first, cachedText: "x", draft: [])
    )
    #expect(stillFailed == .failed)
    #expect(postFailEffects.isEmpty)
}

@Test func previewPolicyRollingAndCaching() {
    var policy = PreviewPolicy()
    #expect(policy.next == .milliseconds(500))
    #expect(policy.window == .wholePhrase)

    let firstCandidate = PreviewCandidate(phraseOffset: 0, end: 120_000, isPause: true)
    let firstKey = policy.prepare(candidate: firstCandidate, limit: SpeechBuffer.previewLimit)
    #expect(firstKey == SliceKey(offset: 0, count: 120_000))
    policy.markAttempted(firstKey!)
    let firstWindow = makeWindow(offset: 0, count: 120_000)
    let firstHyp = Hypothesis(text: "first clause", ids: [10, 11], passes: 1)
    let emitted1 = policy.record(firstHyp, window: firstWindow, isPause: true, elapsed: .milliseconds(80))
    #expect(emitted1?.text == "first clause")
    #expect(emitted1?.range == firstWindow.range)
    #expect(policy.next == firstWindow.range.upperBound + .milliseconds(300))
    #expect(policy.exactHit(for: firstKey!) == firstHyp)
    #expect(policy.draft(for: SliceKey(offset: 0, count: 130_000)) == [10, 11])
    #expect(policy.prepare(candidate: firstCandidate, limit: SpeechBuffer.previewLimit) == nil)

    let slowWindow = makeWindow(offset: 0, count: 140_000)
    _ = policy.record(
        Hypothesis(text: "first clause more", ids: [10, 11, 12], passes: 1),
        window: slowWindow, isPause: false, elapsed: .milliseconds(250)
    )
    #expect(policy.next == slowWindow.range.upperBound + .milliseconds(500))

    let rolledCandidate = PreviewCandidate(phraseOffset: 0, end: 180_000, isPause: false)
    let rolledKey = policy.prepare(candidate: rolledCandidate, limit: SpeechBuffer.previewLimit)
    #expect(rolledKey == SliceKey(offset: 120_000, count: 60_000))
    #expect(policy.window == .tail(anchor: 120_000, prefix: "first clause"))
    #expect(policy.draft(for: SliceKey(offset: 0, count: 180_000)).isEmpty)
    #expect(policy.exactHit(for: SliceKey(offset: 0, count: 180_000)) == nil)

    let tailWindow = SpeechWindow(
        samples: [Float](repeating: 1, count: 60_000)[...],
        range: .zero ..< (Duration.seconds(180_000) / Engine.sampleRate),
        key: rolledKey!
    )
    let emitted2 = policy.record(
        Hypothesis(text: "second clause", ids: [20], passes: 1),
        window: tailWindow, isPause: false, elapsed: .milliseconds(60)
    )
    #expect(emitted2?.text == "first clause second clause")
    #expect(emitted2?.range == tailWindow.range)

    let cleared = policy.finish("", range: tailWindow.range)
    #expect(cleared?.text == "")
    #expect(cleared?.range == tailWindow.range)
    #expect(policy.window == .wholePhrase)
    #expect(policy.next == .milliseconds(500))
}

@Test func speechPhaseTransitionsAndSplits() {
    let config = SpeechConfig(
        pause: 2048, trailingKeep: 1024, preRoll: 1024,
        limit: 4096, searchStart: 2048, sampleRate: 16000
    )

    let (stillWaiting, idleDiscard) = SpeechPhase.waiting.step(cursor: 15872, count: 512, probability: 0.1, config: config)
    #expect(stillWaiting == .waiting)
    #expect(idleDiscard == .discard(15360))

    let (started, preRollDrop) = SpeechPhase.waiting.step(cursor: 2048, count: 512, probability: 0.8, config: config)
    #expect(preRollDrop == .discard(1024))
    guard case .speaking(let startedScores) = started else {
        Issue.record("Expected speaking phase")
        return
    }
    #expect(startedScores == [FrameScore(start: 1024, end: 1536, probability: 0.8)])

    let (pausing1, step1) = started.step(cursor: 1536, count: 512, probability: 0.1, config: config)
    #expect(step1 == .none)
    guard case .pausing(let q1, _) = pausing1 else {
        Issue.record("Expected pausing phase")
        return
    }
    #expect(q1 == 512)
    #expect(pausing1.previewCandidate(offset: 0, cursor: 2048, after: .zero, config: config) == nil)

    let (pausing2, step2) = pausing1.step(cursor: 2048, count: 512, probability: 0.1, config: config)
    #expect(step2 == .none)
    #expect(pausing2.previewCandidate(offset: 0, cursor: 2560, after: .zero, config: config) == PreviewCandidate(phraseOffset: 0, end: 2560, isPause: true))

    let (pausing3, step3) = pausing2.step(cursor: 2560, count: 512, probability: 0.1, config: config)
    #expect(step3 == .none)
    #expect(pausing3.previewCandidate(offset: 0, cursor: 3072, after: .zero, config: config) == PreviewCandidate(phraseOffset: 0, end: 2560, isPause: true))

    let (afterPause, emitAction) = pausing3.step(cursor: 3072, count: 512, probability: 0.1, config: config)
    #expect(afterPause == .waiting)
    #expect(emitAction == .emit(count: 3584, trim: 1024, forced: false))

    let (resumed, resumeAction) = pausing2.step(cursor: 2560, count: 512, probability: 0.9, config: config)
    #expect(resumeAction == .none)
    guard case .speaking = resumed else {
        Issue.record("Expected resumed speaking phase")
        return
    }

    let (afterSplit, splitAction) = resumed.split(cursor: 3072, config: config)
    #expect(splitAction == .emit(count: 2048, trim: 0, forced: true))
    guard case .speaking(let remainingScores) = afterSplit else {
        Issue.record("Expected speaking tail after split")
        return
    }
    #expect(remainingScores.first?.start == 0)

    let (afterFinish, finishAction) = pausing3.finish(cursor: 3072, config: config)
    #expect(afterFinish == .waiting)
    #expect(finishAction == .emit(count: 3072, trim: 512, forced: false))
}
