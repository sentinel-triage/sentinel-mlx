# Alexis (Lexi) Armstrong — contribution record

GitHub: [@domainhaus](https://github.com/domainhaus)

This record connects Lexi's project responsibilities to reviewable work. It
separates the original hackathon contribution from subsequent research and
security work. Linked pull requests may be unmerged; their presence does not
mean a feature is part of the default release.

## Role and scope

**Co-author and Chief Security Officer, SENTINEL research project.**
Lexi contributed to the project's concept and structure, shaped the product and
demo, and advocated an open-source release. Her security responsibilities focus
on policy coordination, private reporting, privacy boundaries and communicating
the limits of the research demonstrator.

This is a project role, not a position at webAI or a claim of employment by a
government body. It does not imply clinical certification, a completed security
audit, or sole authorship of the software. Igor Eduardo led the original
engineering implementation and leads the scientific manuscript.

## Reviewable contributions

| Area | Contribution | Evidence and limits |
| --- | --- | --- |
| Concept, product and demo | Helped define the project and directed the demo experience and later interface requirements. | Existing project team credit; subsequent camera/UI work in [PR #2](https://github.com/sentinel-triage/sentinel-mlx/pull/2). |
| Security governance | Proposed a root security policy covering reporting ownership, privacy, dependency exposure, model/artifact handling, offline boundaries and coordinated disclosure. | [Security-policy branch](https://github.com/sentinel-triage/sentinel-mlx/tree/security-policy); subject to maintainer review and merge. |
| Temporal tracking | Directed the addition of person IDs and observed-posture duration, with explicit limits on interpreting duration as injury time. | [PR #1](https://github.com/sentinel-triage/sentinel-mlx/pull/1), opened by `domainhaus`; research implementation, not clinical validation. |
| Model research | Directed public-data training, evaluation and model-size comparisons for posture, visible blood and a separate chronic-wound pilot. | [PR #2](https://github.com/sentinel-triage/sentinel-mlx/pull/2), opened by `domainhaus`, with reproducible scripts, reports and artifact provenance. A chronic-wound model is not a trauma or scar classifier. |
| Mobile prototype | Directed the minimal English camera UI, portrait/landscape behavior and iPhone preview requirements. | Native SwiftUI/Core ML source and Mac-side checks in PR #2. Physical iPhone and field validation were not completed in those reported experiments. |
| Research communication | Contributed review, product framing and explicit separation of posture observations from medical urgency. | Proposed manuscript contribution: Conceptualization; Writing – review and editing. Final author approval and publication status are separate decisions. |

## Implementation attribution

The post-hackathon work linked above was directed by Lexi and developed with
AI coding assistance. The implementation history includes commits authored by
Codex. Opening a PR and directing experiments should not be represented as
manually writing every line of code, independently performing every analysis,
or reproducing all later experiments led by Igor. The policy and this record
are submitted through Lexi's `domainhaus` account for project review.

## Award context

SENTINEL was the winning Enterprise Track submission in the webAI YOLO26 MLX
Build Challenge 2026. A
[confirmation letter transcribed on Igor's site](https://igoreduardo.com/writing/webai-sentinel-confirmation.html)
identifies Alexis Armstrong as a team member and Igor as the original engineer.
That linked page is a republished transcript, not an independently inspected
original letter. The award concerns the hackathon submission; it is not an
endorsement of later models, security certification or clinical performance.

## Further security contributions

These are proposed next deliverables, not completed findings or tests:

- A threat model for local camera data, dependencies, model provisioning and
  repository/release access, with named owners for mitigations.
- A reproducible offline-runtime check covering all active network interfaces
  and connection attempts after provisioning, rather than Wi-Fi-off operation alone.
- An inventory of pinned dependencies and model sources, with release integrity
  checks and a documented update process.
- A privacy review of frame retention, logs, screenshots and test fixtures.
- A launch review that reconciles README/demo claims with measured behavior and
  removes any implication that posture alone establishes medical urgency.

Evidence for those deliverables should be added only after the corresponding
work is performed and reviewed.
