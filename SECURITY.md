# Security Policy

SENTINEL is research software, **not a medical device**. It must not be used
for clinical triage decisions, real-patient care, or real emergency response.
Security reports are welcome because contributors run the software on their
own devices and may process sensitive camera images.

## Security coordination

**Alexis (Lexi) Armstrong ([@domainhaus](https://github.com/domainhaus))**
coordinates the project's security policy and vulnerability-report handling.
**Igor Eduardo ([@nomad-link-id](https://github.com/nomad-link-id))** coordinates
technical investigation and fixes with the maintainers. These are project
responsibilities; this policy is not a security certification or a claim of
clinical validation.

## Supported versions

| Version | Security maintenance |
| --- | --- |
| Latest commit on `main` | Reports reviewed; fixes target `main` |
| Research branches, older tags and pre-releases | No guaranteed backports; reports still welcome |

Please identify the affected commit or release. A supported version is not a
promise that it is free of vulnerabilities.

## Report a vulnerability privately

**Do not disclose vulnerability details in a public issue, discussion or pull request.**

When GitHub private vulnerability reporting is enabled, use the repository's
**Security** tab and **Report a vulnerability**, or the
[private reporting form](https://github.com/sentinel-triage/sentinel-mlx/security/advisories/new).
The presence of this file does not enable that feature. GitHub currently offers
it for public repositories, so it may be unavailable before the project launches.

If the form is unavailable, email **studentcnnbd@gmail.com** with the subject
`SENTINEL security report`. Send only a brief, non-sensitive summary initially;
the maintainers will arrange an appropriate private channel for details.
Do not attach credentials, patient images, personal data or confidential datasets.

Once a private channel is established, useful information includes:

- affected commit, component and dependency versions;
- expected behavior, observed behavior and potential impact;
- minimal reproduction steps using synthetic or de-identified data;
- operating system, hardware and relevant runtime versions;
- sanitized logs, and whether the issue occurs during installation, startup,
  camera inference, model loading or export;
- your preferred contact method and whether you want public credit.

A working exploit is not required to report a concern. If impact or scope is
uncertain, report privately and let the maintainers assess it.

## Response and disclosure

This is a small research project, without a staffed incident-response service.
We **aim** to acknowledge reports within **5 business days** and provide an
initial assessment within **14 calendar days**. These are targets, not guaranteed
service levels or deadlines for a fix. If we miss them, please follow up privately.

We will discuss impact, affected versions, mitigations and a coordinated
disclosure timeline with the reporter. Fix availability and disclosure dates
depend on the issue and any upstream coordination. We will seek permission
before naming a reporter and respect requests for anonymity. No paid bug bounty
is offered by this policy.

## Scope

Reports may concern:

- repository code, camera handling, inference, scripts and setup/download tooling;
- unintended recording, retention, logging or disclosure of camera frames and
  other sensitive information;
- unexpected outbound connections during the intended offline inference workflow;
- unsafe loading, provenance or integrity handling of model or dataset artifacts
  distributed or referenced by the project;
- dependency vulnerabilities that affect SENTINEL, including unsafe integration
  or configuration. Report those here and, where appropriate, upstream.

Ordinary accuracy limitations, missed detections and performance questions
belong in regular issues **when they contain no sensitive data**. A suspected
security cause, deliberate tampering or privacy impact should be reported
privately instead. Upstream coordination does not remove an affected dependency
from our assessment of the project's exposure.

## Offline boundary and current limits

The intended camera-inference workflow processes frames locally after dependencies
and model files have been provisioned. Installation, package updates and model
or dataset downloads can require network access; they are separate from that
runtime boundary. Reports should state which phase produced a connection.

Running with Wi-Fi disabled demonstrates operation without that connection; it
does **not** establish that every interface is blocked, that dependencies never
attempt network access, or that the application enforces a network sandbox.
This policy does not claim an independent security audit or an enforced
zero-egress guarantee. Device access controls and network restrictions remain
part of the operator's environment.

## Responsible testing

Use systems and data you own or have explicit permission to test. Use the
minimum non-destructive steps needed to demonstrate a problem. Do not access
other people's data, test on real patients, interrupt emergency operations,
use social engineering, or degrade third-party services.

If you encounter sensitive information, stop collecting it, avoid retaining or
sharing it, and notify the maintainers privately. Good-faith reports following
these boundaries are welcome. The maintainers cannot authorize testing against
GitHub, other third-party infrastructure, or systems they do not control.
