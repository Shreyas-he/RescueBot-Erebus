# Security & Competition Integrity Policy

## Scope
`RescueBot-Erebus` is a self-contained robotics controller built strictly on permitted Webots R2023b and Erebus v26.1 runtime interfaces (`controller.Robot`).

- No network sockets, cloud APIs, telemetry exfiltration, or credential storage are used at runtime.
- No secrets, API keys, tokens, or personal host configurations are stored in this repository.
- Official simulator files, world definitions, and answer matrices are excluded and never accessed by the controller.

## Reporting a Concern
If you discover a security concern, accidental sensitive artifact, or integrity violation, please open a private report with the repository maintainer (`@Shreyas-he`) before public disclosure.
