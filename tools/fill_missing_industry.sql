-- Fill industry for the last 14 rows, using labels already in the table and
-- staying consistent with each row's (now reliable) sector.

USE Stock_market_new_data;

-- Commodities ---------------------------------------------------------------
-- Alkyl Amines Chemicals: aliphatic amines producer.
UPDATE company SET industry='Chemicals' WHERE symbol='ALKYLAMINE' AND (industry IS NULL OR industry='');

-- Consumer Discretionary ----------------------------------------------------
-- Alok Industries and Vedant Fashions (Manyavar) are both textile/apparel.
UPDATE company SET industry='Textiles' WHERE symbol='ALOKINDS' AND (industry IS NULL OR industry='');
UPDATE company SET industry='Textiles' WHERE symbol='MANYAVAR' AND (industry IS NULL OR industry='');

-- Campus Activewear (footwear) and V-Guard (electricals) both sit under
-- Consumer Durables in NSE's scheme, alongside Amber, Crompton and Dixon.
UPDATE company SET industry='Consumer Durables' WHERE symbol='CAMPUS' AND (industry IS NULL OR industry='');
UPDATE company SET industry='Consumer Durables' WHERE symbol='VGUARD' AND (industry IS NULL OR industry='');

-- Ventive Hospitality: hotels, so Consumer Services with IRCTC and Nykaa.
UPDATE company SET industry='Consumer Services' WHERE symbol='VENTIVE' AND (industry IS NULL OR industry='');

-- Fast Moving Consumer Goods ------------------------------------------------
UPDATE company SET industry='Fast Moving Consumer Goods' WHERE symbol='GODREJAGRO' AND (industry IS NULL OR industry='');
UPDATE company SET industry='Fast Moving Consumer Goods' WHERE symbol='JYOTHYLAB'  AND (industry IS NULL OR industry='');

-- Healthcare -----------------------------------------------------------------
-- Metropolis Healthcare: diagnostic labs.
UPDATE company SET industry='Healthcare' WHERE symbol='METROPOLIS' AND (industry IS NULL OR industry='');

-- Industrials / Capital Goods ------------------------------------------------
-- Finolex (PVC pipes), Inox India (cryogenic tanks), Kirloskar Brothers and
-- KSB (industrial pumps), Praj (process plants) are all equipment makers.
UPDATE company SET industry='Capital Goods' WHERE symbol='FINPIPE'    AND (industry IS NULL OR industry='');
UPDATE company SET industry='Capital Goods' WHERE symbol='INOXINDIA'  AND (industry IS NULL OR industry='');
UPDATE company SET industry='Capital Goods' WHERE symbol='KIRLOSBROS' AND (industry IS NULL OR industry='');
UPDATE company SET industry='Capital Goods' WHERE symbol='KSB'        AND (industry IS NULL OR industry='');
UPDATE company SET industry='Capital Goods' WHERE symbol='PRAJIND'    AND (industry IS NULL OR industry='');

-- Verify ---------------------------------------------------------------------
SELECT
    SUM(sector   IS NULL OR sector='')   AS missing_sector,
    SUM(industry IS NULL OR industry='') AS missing_industry,
    COUNT(*)                             AS total_companies,
    COUNT(DISTINCT sector)               AS distinct_sectors,
    COUNT(DISTINCT industry)             AS distinct_industries
FROM company;
