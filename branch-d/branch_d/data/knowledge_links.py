"""Commodity and currency links from domain knowledge -- NOT measured, NOT used by the model.

Each entry: (NSE symbol, direction, reason). Direction is what a RISE in the driver
usually does to the company: "+" helps, "-" hurts, "+/-" mixed or passed through.
These are general business relationships; how strongly (or whether) a stock actually
moves with the driver day to day is a separate, measurable question -- see
BRANCH_D_GATE_RESULT.md, where several curated crude/gold/USDINR links were not
supported by next-day data.

Recorded in stock_data.index_master / company_index by link_knowledge_to_index_tables.py
(index ids 125-138). The crude oil / gold / USDINR links (ids 122-124) live in
macro_links.py, which is frozen with the Branch D v2 gate.
"""
from __future__ import annotations

KNOWLEDGE_LINKS: dict[str, tuple[int, str, list[tuple[str, str, str]]]] = {
    "SILVER": (125, "SILVER LINKED", [
        ("HINDZINC", "+", "large silver producer; silver is a big share of profit"),
        ("VEDL", "+", "owns the majority of Hindustan Zinc"),
        ("WAAREEENER", "-", "solar cells use silver paste"),
        ("PREMIERENE", "-", "solar cells use silver paste"),
    ]),
    "NATURALGAS": (126, "NATURAL GAS LINKED", [
        ("ONGC", "+", "largest domestic gas producer"),
        ("OIL", "+", "gas producer"),
        ("GAIL", "+/-", "gas transmission and marketing"),
        ("PETRONET", "+/-", "LNG import terminals; high prices cut volumes"),
        ("IGL", "-", "city gas: gas is the input cost"),
        ("MGL", "-", "city gas: gas is the input cost"),
        ("ATGL", "-", "city gas: gas is the input cost"),
        ("CHAMBLFERT", "-", "urea from gas (partly offset by subsidy)"),
        ("RCF", "-", "urea and ammonia from gas"),
        ("FACT", "-", "fertiliser from gas / ammonia"),
        ("DEEPAKFERT", "-", "ammonia made from gas"),
        ("COROMANDEL", "-", "buys ammonia for complex fertilisers"),
    ]),
    "COPPER": (127, "COPPER LINKED", [
        ("HINDCOPPER", "+", "copper miner"),
        ("HINDALCO", "+/-", "copper smelting (Birla Copper); earns processing margins"),
        ("VEDL", "+/-", "copper smelting"),
        ("POLYCAB", "-", "wires and cables: copper is the main input, mostly passed on"),
        ("KEI", "-", "wires and cables: copper input"),
        ("RRKABEL", "-", "wires and cables: copper input"),
        ("FINCABLES", "-", "wires and cables: copper input"),
        ("HAVELLS", "-", "cables and electricals: copper input"),
    ]),
    "ALUMINIUM": (128, "ALUMINIUM LINKED", [
        ("HINDALCO", "+", "aluminium producer (and Novelis)"),
        ("NATIONALUM", "+", "aluminium and alumina producer"),
        ("VEDL", "+", "large aluminium producer"),
    ]),
    "STEEL": (129, "STEEL AND IRON ORE LINKED", [
        ("TATASTEEL", "+", "steel producer"),
        ("JSWSTEEL", "+", "steel producer"),
        ("SAIL", "+", "steel producer"),
        ("JINDALSTEL", "+", "steel producer"),
        ("JSL", "+", "stainless steel producer"),
        ("NMDC", "+", "iron ore miner; ore prices follow steel"),
    ]),
    "ZINC": (130, "ZINC LINKED", [
        ("HINDZINC", "+", "India's zinc producer"),
        ("VEDL", "+", "owns the majority of Hindustan Zinc"),
    ]),
    "COAL": (131, "COAL LINKED", [
        ("COALINDIA", "+", "coal producer; e-auction premiums follow coal prices"),
        ("NLCINDIA", "+/-", "lignite miner and power generator"),
        ("ADANIENT", "+/-", "coal trading and mining"),
        ("NTPC", "-", "coal is fuel; mostly passed through in tariffs"),
        ("ADANIPOWER", "-", "imported-coal power plants"),
        ("TATAPOWER", "+/-", "imported-coal plants, offset by Indonesian mines"),
        ("JSWENERGY", "-", "coal-fired generation"),
        ("ULTRACEMCO", "-", "cement: coal / petcoke is the main fuel"),
        ("SHREECEM", "-", "cement: fuel cost"),
        ("AMBUJACEM", "-", "cement: fuel cost"),
        ("ACC", "-", "cement: fuel cost"),
        ("DALBHARAT", "-", "cement: fuel cost"),
        ("RAMCOCEM", "-", "cement: fuel cost"),
        ("JKCEMENT", "-", "cement: fuel cost"),
        ("TATASTEEL", "-", "coking coal is a major input"),
        ("JSWSTEEL", "-", "coking coal is a major input"),
        ("SAIL", "-", "coking coal is a major input"),
        ("JINDALSTEL", "-", "coking coal is a major input"),
    ]),
    "RUBBER": (132, "NATURAL RUBBER LINKED", [
        ("MRF", "-", "tyres: rubber is the largest raw material"),
        ("APOLLOTYRE", "-", "tyres: rubber input"),
        ("CEATLTD", "-", "tyres: rubber input"),
        ("BALKRISIND", "-", "tyres: rubber input"),
        ("JKTYRE", "-", "tyres: rubber input"),
    ]),
    "COTTON": (133, "COTTON LINKED", [
        ("TRIDENT", "-", "home textiles and yarn: cotton input"),
        ("WELSPUNLIV", "-", "home textiles: cotton input"),
        ("KPRMILL", "+/-", "spinner and garment maker"),
        ("PAGEIND", "-", "innerwear: cotton fabric input"),
    ]),
    "SUGAR": (134, "SUGAR LINKED", [
        ("BALRAMCHIN", "+", "sugar mill"),
        ("TRIVENI", "+", "sugar mill"),
        ("EIDPARRY", "+", "sugar mill"),
    ]),
    "PALMOIL": (135, "PALM AND EDIBLE OIL LINKED", [
        ("AWL", "+/-", "edible oil seller: prices and margins move with oil"),
        ("HINDUNILVR", "-", "soaps: palm oil derivatives"),
        ("GODREJCP", "-", "soaps: palm oil derivatives"),
        ("JYOTHYLAB", "-", "soaps and detergents: palm oil input"),
        ("NESTLEIND", "-", "fats and oils input"),
        ("BRITANNIA", "-", "biscuits: palm oil input"),
    ]),
    "EURINR": (136, "EURINR LINKED", [
        ("MOTHERSON", "+", "large European revenue"),
        ("SONACOMS", "+", "exports to Europe"),
        ("BHARATFORG", "+", "exports to Europe"),
        ("ENDURANCE", "+", "European subsidiaries"),
    ]),
    "JPYINR": (137, "JPYINR LINKED", [
        ("MARUTI", "-", "royalty and imported parts paid in yen to Suzuki"),
    ]),
    "GBPINR": (138, "GBPINR LINKED", [
        ("TMPV", "+", "Jaguar Land Rover earns in pounds"),
    ]),
}
