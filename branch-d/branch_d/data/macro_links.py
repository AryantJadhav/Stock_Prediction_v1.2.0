"""Curated macro -> company links: domain knowledge fixed before seeing any data.

Targets are NSE symbols, or "industry:<name>" for a whole industry (used only
where the entire industry shares the exposure). Every entry carries its reason
so the graph can be audited. Correlation edges are fitted separately from data;
comparing the two is itself a finding (see branch_d.evaluation.explain).
"""
from __future__ import annotations

import pandas as pd

CRUDE = "macro:CRUDEOIL"
GOLD = "macro:GOLD"
USDINR = "macro:USDINR"

HARD_LINKS: dict[str, list[tuple[str, str]]] = {
    CRUDE: [
        ("ONGC", "upstream producer: realisations track crude"),
        ("OIL", "upstream producer: realisations track crude"),
        ("RELIANCE", "refining and petrochemicals margins"),
        ("BPCL", "oil marketing: crude is the input cost"),
        ("HINDPETRO", "oil marketing: crude is the input cost"),
        ("IOC", "oil marketing: crude is the input cost"),
        ("MRPL", "standalone refiner"),
        ("GAIL", "gas pricing indexed to crude"),
        ("PETRONET", "LNG contracts indexed to crude"),
        ("IGL", "city gas: input cost"),
        ("MGL", "city gas: input cost"),
        ("CASTROLIND", "lubricants: base oil is a crude derivative"),
        ("ASIANPAINT", "paints: crude-derived solvents and monomers"),
        ("BERGEPAINT", "paints: crude-derived solvents and monomers"),
        ("PIDILITIND", "adhesives: VAM is a crude derivative"),
        ("MRF", "tyres: synthetic rubber and carbon black"),
        ("APOLLOTYRE", "tyres: synthetic rubber and carbon black"),
        ("CEATLTD", "tyres: synthetic rubber and carbon black"),
        ("BALKRISIND", "tyres: synthetic rubber and carbon black"),
        ("JKTYRE", "tyres: synthetic rubber and carbon black"),
        ("INDIGO", "airline: jet fuel is the largest cost"),
        ("ASTRAL", "plastic pipes: PVC resin"),
        ("SUPREMEIND", "plastic products: polymer resin"),
        ("FINPIPE", "PVC pipes and resin"),
        ("DEEPAKNTR", "chemicals: benzene/phenol feedstock"),
        ("AARTIIND", "chemicals: benzene feedstock"),
    ],
    GOLD: [
        ("TITAN", "jewellery retail: gold is inventory and demand driver"),
        ("KALYANKJIL", "jewellery retail"),
        ("MUTHOOTFIN", "gold-loan lender: collateral value"),
        ("MANAPPURAM", "gold-loan lender: collateral value"),
    ],
    USDINR: [
        ("industry:Information Technology", "services exporters: USD revenue"),
        ("SUNPHARMA", "pharma exporter: USD revenue"),
        ("DRREDDY", "pharma exporter: USD revenue"),
        ("CIPLA", "pharma exporter: USD revenue"),
        ("DIVISLAB", "API exporter: USD revenue"),
        ("AUROPHARMA", "pharma exporter: USD revenue"),
        ("LUPIN", "pharma exporter: USD revenue"),
        ("BPCL", "crude imports priced in USD"),
        ("HINDPETRO", "crude imports priced in USD"),
        ("IOC", "crude imports priced in USD"),
    ],
}


def resolve_hard_links(universe: pd.DataFrame,
                       links: dict[str, list[tuple[str, str]]] = HARD_LINKS,
                       ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Map symbols / industries to company ids present in `universe`.

    `universe` needs company_id, symbol and industry columns (one row per company).
    Returns (resolved links, unresolved targets per macro node). Unresolved
    targets are reported, never silently dropped.
    """
    companies = universe.drop_duplicates("company_id")
    dup = companies.symbol[companies.symbol.duplicated()]
    if len(dup):
        raise ValueError(f"symbols map to more than one company_id: {sorted(dup)}")
    by_symbol = dict(zip(companies.symbol, companies.company_id))

    resolved: dict[str, list[str]] = {}
    unresolved: dict[str, list[str]] = {}
    for macro, targets in links.items():
        ids: list[str] = []
        for target, _reason in targets:
            if target.startswith("industry:"):
                members = companies.loc[companies.industry == target.split(":", 1)[1], "company_id"]
                if members.empty:
                    unresolved.setdefault(macro, []).append(target)
                ids.extend(members)
            elif target in by_symbol:
                ids.append(by_symbol[target])
            else:
                unresolved.setdefault(macro, []).append(target)
        resolved[macro] = sorted(set(ids))
    return resolved, unresolved
