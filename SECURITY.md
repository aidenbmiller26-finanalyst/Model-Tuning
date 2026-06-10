# Security Policy

## Supported versions

This is a research/reference project. Security fixes are applied to the `main`
branch only; there are no long-term support branches.

## Reporting a vulnerability

**Please do not open a public GitHub issue for security vulnerabilities.**

Instead, report privately so the issue can be addressed before disclosure:

- Use GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
  ("Report a vulnerability" under the repository's **Security** tab), **or**
- Email the maintainer at **happystation991@gmail.com** with the subject
  `SECURITY: <short summary>`.

Please include:

- A description of the issue and its potential impact.
- Steps to reproduce (a minimal proof of concept if possible).
- Any suggested remediation.

You can expect an initial acknowledgement within **5 business days**. Once the
issue is confirmed, a fix will be prioritized and you will be credited in the
release notes unless you prefer to remain anonymous.

## Handling secrets

This project calls the Anthropic API and reads `ANTHROPIC_API_KEY` from the
environment (or a local `.env`, which is git-ignored).

- **Never commit API keys.** `.env` is excluded by `.gitignore`; use
  `.env.example` as a template.
- If you believe a key was committed, **rotate it immediately** at the provider
  and scrub it from history (e.g. with `git filter-repo`) before pushing.
- Input packs are built from **public** financial data (SEC EDGAR). Do not place
  proprietary or non-public material in `data/` if the repository is public.
