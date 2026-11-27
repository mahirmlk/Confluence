# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes       |

## Reporting a Vulnerability

If you discover a security vulnerability in Confluence, please report it responsibly.

**Do not open a public GitHub issue for security vulnerabilities.**

### How to Report

1. Email or DM with details of the vulnerability
2. Include:
   - Description of the issue
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

3. Allow reasonable time for a fix before public disclosure

### What We Will Do

- Acknowledge receipt within 48 hours
- Provide an estimated timeline for a fix
- Credit you in the changelog (unless you prefer anonymity)

## Security Considerations

### Current Architecture

- **No authentication** — the API is designed for local development and trusted deployments. For production, place behind an authenticated reverse proxy.
- **Rate limiting** — HTTP routes use a process-local fixed-window limiter (60 requests/minute/client IP); assistant calls have a separate process-local limit. These limits do not provide cross-instance quotas or a cost boundary, and WebSocket routes need separate controls.
- **Input validation** — Pydantic schemas enforce bounds on all request fields.
- **CORS** — configurable via `CORS_ORIGINS` env var. Never set to `*` in production.
- **WebSocket DoS protection** — all user-controlled parameters (resolution, n_estimators, max_depth, n_epochs, max_epochs) are clamped to safe maximums.

### Known Limitations

- The current API has no authentication or tenant ownership model. Uploaded dataset IDs are not bound to an authenticated user.
- Rate-limit state is process-local. It is not reliable as a distributed abuse or spend control.
- Redis is configured with a password in the development Compose stack; its local fallback password is weak and must not be reused in deployment.
- CSV parsing enforces a 10 MiB file limit using a bounded read. Reverse proxies and any future serverless upload path still need a request-body limit before multipart parsing.
- No HTTPS termination — use a reverse proxy (Nginx, Caddy) for TLS
- No request logging or audit trail
- No brute-force protection

### Best Practices for Deployment

1. **Never expose Redis to the public internet** without authentication
2. **Use HTTPS** via a reverse proxy (Nginx, Caddy, Cloudflare)
3. **Set `CORS_ORIGINS`** to your exact frontend domain — never `*`
4. **Keep the backend non-root** (the current backend image uses `appuser`)
5. **Add shared rate limits and request-size limits** at the edge for any public deployment
6. **Monitor logs** for unusual request patterns
7. **Keep dependencies updated** — run `pip audit` and `npm audit` regularly

### Provider privacy

The assistant does not call an external provider by default. A request must explicitly set `allow_provider: true`; the UI exposes a consent control explaining that the question and selected algorithm/dataset context are sent to the configured provider. Provider credentials must remain server-side. This per-request consent does not provide a provider budget, tenant quota, or kill switch.

### Dependency Auditing

```bash
# Backend
cd backend && pip-audit

# Frontend
cd frontend && npm audit
```

## Past Vulnerabilities

None reported yet.
