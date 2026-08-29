// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// Second-generation anchor registry. AnchorRegistry (v1) records what a
/// recorder claimed; it does not record what claim it was about, nor under
/// which metric the claim should later be judged. Both gaps are load-bearing:
///
///   - v1 stores three digests but not the metric and threshold the protocol
///     says are committed, so a verifier cannot recover, from the chain alone,
///     the predicate a challenge is supposed to evaluate.
///   - v1's monotonic localSeq prevents backfilling but does not prevent a
///     recorder from anchoring two conflicting claims about the *same* stage
///     execution at seq k and k+1. Ordering is not uniqueness.
///
/// v2 adds a policy digest, a canonical execution identifier with a uniqueness
/// rule, and a per-recorder hash chain. Together these give three properties,
/// and deliberately not a fourth:
///
///   1. No backfilling (inherited from v1's monotonic localSeq).
///   2. No equivocation on one stage execution, once either claim lands:
///      the second anchor under the same execId reverts.
///   3. Fork-evidence: two commitments sharing a prevCommitmentHash but
///      differing in linkHash are attributable proof of a fork by that
///      recorder, verifiable by anyone holding both.
///
/// Not provided: detection of a fork whose branches are never both revealed.
/// A partitioned recorder can sign two branches offline and disclose only one,
/// and no rule enforceable at anchor time sees the branch that never arrives.
/// That bound needs an external timestamping witness, which is outside this
/// protocol's assumptions.
///
/// As in v1, anchoring asserts only that a claim was made, never that the
/// underlying computation was honest. Soundness against a lying recorder is
/// enforced off-chain by re-execution against the committed policy.
contract AnchorRegistryV2 {
    struct Commitment {
        bytes32 inputDigest;
        bytes32 outputDigest;
        bytes32 contextDigest;
        /// H(canonical(metric_id, tau, model_pin, retention_deadline)). Pins the
        /// predicate a later challenge must evaluate, so the metric and threshold
        /// are in the anchored record rather than only in the protocol's prose.
        bytes32 policyDigest;
        /// linkHash of this recorder's previous commitment, or 0 for its first.
        bytes32 prevCommitmentHash;
        address recorder;
        uint64 localSeq;
        uint64 anchoredAt;
    }

    /// execId and linkHash are carried by CommitmentAnchored rather than stored
    /// per commitment. Both are recoverable from logs, which is already how this
    /// registry expects verifiers to read it, and each avoided cold SSTORE is
    /// roughly a fifth of an anchor's total gas. The rules that need them at
    /// call time read execCommitted and head, not the struct.
    ///
    /// commitmentId => commitment. commitmentId stays caller-chosen (e.g.
    /// keccak256(recorder, localSeq)) so a partitioned recorder can compute it
    /// offline, before the anchor call it cannot yet make.
    mapping(bytes32 => Commitment) public commitments;

    /// recorder => highest localSeq anchored so far.
    mapping(address => uint64) public lastSeq;

    /// recorder => execId => committed. Enforces one claim per stage execution.
    mapping(address => mapping(bytes32 => bool)) public execCommitted;

    /// recorder => linkHash of its most recent commitment. A new commitment
    /// must extend this exact head, which is what makes the log append-only
    /// per recorder rather than merely ordered.
    mapping(address => bytes32) public head;

    event CommitmentAnchored(
        bytes32 indexed commitmentId,
        address indexed recorder,
        bytes32 indexed execId,
        uint64 localSeq,
        bytes32 inputDigest,
        bytes32 outputDigest,
        bytes32 contextDigest,
        bytes32 policyDigest,
        bytes32 prevCommitmentHash,
        bytes32 linkHash
    );

    error AlreadyAnchored(bytes32 commitmentId);
    error SequenceNotMonotonic(address recorder, uint64 lastSeq, uint64 attempted);
    error ExecutionAlreadyCommitted(address recorder, bytes32 execId);
    error ChainNotExtended(address recorder, bytes32 expectedPrev, bytes32 providedPrev);

    /// Anchors one stage commitment. Reverts unless it is new (commitmentId
    /// unused), ordered (localSeq strictly increasing), unique (no prior claim
    /// for this recorder's execId), and extending (prevCommitmentHash equals
    /// this recorder's current head).
    function anchor(
        bytes32 commitmentId,
        bytes32 inputDigest,
        bytes32 outputDigest,
        bytes32 contextDigest,
        bytes32 policyDigest,
        bytes32 execId,
        bytes32 prevCommitmentHash,
        uint64 localSeq
    ) external returns (bytes32 linkHash) {
        if (commitments[commitmentId].anchoredAt != 0) {
            revert AlreadyAnchored(commitmentId);
        }
        uint64 prevSeq = lastSeq[msg.sender];
        if (localSeq <= prevSeq) {
            revert SequenceNotMonotonic(msg.sender, prevSeq, localSeq);
        }
        if (execCommitted[msg.sender][execId]) {
            revert ExecutionAlreadyCommitted(msg.sender, execId);
        }
        bytes32 expectedPrev = head[msg.sender];
        if (prevCommitmentHash != expectedPrev) {
            revert ChainNotExtended(msg.sender, expectedPrev, prevCommitmentHash);
        }

        linkHash = keccak256(
            abi.encode(
                commitmentId,
                inputDigest,
                outputDigest,
                contextDigest,
                policyDigest,
                execId,
                prevCommitmentHash,
                msg.sender,
                localSeq
            )
        );

        commitments[commitmentId] = Commitment({
            inputDigest: inputDigest,
            outputDigest: outputDigest,
            contextDigest: contextDigest,
            policyDigest: policyDigest,
            prevCommitmentHash: prevCommitmentHash,
            recorder: msg.sender,
            localSeq: localSeq,
            anchoredAt: uint64(block.timestamp)
        });
        lastSeq[msg.sender] = localSeq;
        execCommitted[msg.sender][execId] = true;
        head[msg.sender] = linkHash;

        emit CommitmentAnchored(
            commitmentId,
            msg.sender,
            execId,
            localSeq,
            inputDigest,
            outputDigest,
            contextDigest,
            policyDigest,
            prevCommitmentHash,
            linkHash
        );
    }

    function getCommitment(bytes32 commitmentId) external view returns (Commitment memory) {
        return commitments[commitmentId];
    }
}
