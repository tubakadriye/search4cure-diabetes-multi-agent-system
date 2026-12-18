from __future__ import annotations


def mfa_claims_satisfied(
    claims: dict,
    *,
    required_acr: str = "",
    accepted_amr_values: set[str] | None = None,
) -> bool:
    """Check provider-specific OpenID Connect MFA assurance claims.

    OIDC does not standardize a universal MFA claim value. Deployments must
    configure an assurance class (`acr`) or authentication method (`amr`) that
    their identity provider documents as MFA-protected.
    """
    # If an operator specifies an assurance class, it is the authoritative
    # requirement. Do not let a weaker AMR value bypass a configured ACR.
    if required_acr:
        return claims.get("acr") == required_acr
    accepted = {value.lower() for value in (accepted_amr_values or set())}
    amr = claims.get("amr", [])
    if isinstance(amr, str):
        amr = [amr]
    return bool(set(str(item).lower() for item in amr) & accepted)
