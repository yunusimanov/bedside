# Security Policy

## Supported versions

Security fixes are released for the latest minor version.

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Reporting a vulnerability

Please do not report security vulnerabilities through public GitHub issues.

Report them privately, either through
[GitHub private vulnerability reporting](https://github.com/yunusimanov/bedside/security/advisories/new)
or by email to yunus.imanov.fz@student.aztu.edu.az.

Please include:

- a description of the issue and its impact,
- steps to reproduce or a proof of concept,
- the affected version.

You will receive an acknowledgement within 5 working days. Once the issue is
confirmed, a fix and an advisory will be published and you will be credited
unless you prefer otherwise.

## Scope

Of particular interest are issues that could make a reported bound, p-value
or threshold guarantee wrong, for example numerical errors in the exact
binomial computations, because such errors could support an unsafe
deployment decision.
