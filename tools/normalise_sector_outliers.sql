-- Fold twelve outlier rows into the dominant vocabulary.
--
-- These came across from Stock_data with either a blank sector or a one-off
-- label. Each singleton label hashes to its own category, so branch-a treats
-- that company as unrelated to its actual peers while learning almost nothing
-- from a category of size one. Folding them in is the point of the exercise.
--
-- Where an industry was already correct it is kept; only the sector is filled.
-- Two industry labels are also collapsed (Specialty Chemicals -> Chemicals,
-- Beverages -> Fast Moving Consumer Goods) for the same reason.

USE Stock_market_new_data;

-- Blank sector, industry already correct ------------------------------------
UPDATE company SET sector='Financial Services'     WHERE symbol='AIIL'       AND (sector IS NULL OR sector='');
UPDATE company SET sector='Financial Services'     WHERE symbol='APTUS'      AND (sector IS NULL OR sector='');
UPDATE company SET sector='Financial Services'     WHERE symbol='BAJAJHLDNG' AND (sector IS NULL OR sector='');
UPDATE company SET sector='Healthcare'             WHERE symbol='APOLLOHOSP' AND (sector IS NULL OR sector='');
UPDATE company SET sector='Consumer Discretionary' WHERE symbol='AMBER'      AND (sector IS NULL OR sector='');
UPDATE company SET sector='Consumer Discretionary' WHERE symbol='ARE&M'      AND (sector IS NULL OR sector='');
UPDATE company SET sector='Commodities'            WHERE symbol='ANURAS'     AND (sector IS NULL OR sector='');

-- Blank sector AND blank industry -------------------------------------------
-- Dr. Agarwal's Health Care (eye hospitals) and Akums Drugs & Pharmaceuticals.
UPDATE company SET sector='Healthcare', industry='Healthcare'
    WHERE symbol='AGARWALEYE' AND (sector IS NULL OR sector='');
UPDATE company SET sector='Healthcare', industry='Healthcare'
    WHERE symbol='AKUMS'      AND (sector IS NULL OR sector='');

-- Singleton sector labels folded into the dominant equivalents ---------------
-- Aarti Industries: every other chemical company sits under Commodities.
UPDATE company SET sector='Commodities', industry='Chemicals'
    WHERE symbol='AARTIIND';

-- Allied Blenders and Distillers: NSE files alcoholic beverages under FMCG,
-- which is where the other 30 consumer-goods names already are.
UPDATE company SET sector='Fast Moving Consumer Goods', industry='Fast Moving Consumer Goods'
    WHERE symbol='ABDL';

-- 360 ONE WAM: the verbose NBFC label is unique to this row; its peers
-- (Nuvama, Motilal Oswal, ICICI AMC) are Financial Services / Capital Markets.
UPDATE company SET sector='Financial Services', industry='Capital Markets'
    WHERE symbol='360ONE';

-- Verify ---------------------------------------------------------------------
SELECT COUNT(*) AS blank_or_null_sector FROM company WHERE sector IS NULL OR sector='';
SELECT sector, COUNT(*) AS n FROM company GROUP BY sector ORDER BY n DESC;
SELECT industry, COUNT(*) AS n FROM company GROUP BY industry ORDER BY n DESC;
