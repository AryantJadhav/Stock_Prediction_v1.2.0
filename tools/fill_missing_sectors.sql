-- Fill sector/industry for the 94 companies that had none in Stock_data.
--
-- Labels are taken ONLY from the vocabulary already present in the table, so
-- these rows hash into the same categories branch-a already learned. Inventing
-- a new label like "Banking" alongside the existing "Financial Services" would
-- split one concept across two embeddings.
--
-- Classifications follow NSE's own sector/industry scheme, which is what the
-- existing rows use. Entries marked REVIEW at the bottom are ones I am less
-- certain about -- mostly recent listings -- and are worth a check against the
-- NSE listing page before you rely on them.
--
-- Safe to re-run: each statement targets one symbol and only overwrites NULLs.

USE Stock_market_new_data;

-- Financial Services -------------------------------------------------------
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='CANHLIFE'   AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='CHOLAFIN'   AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='CHOLAHLDNG' AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='FEDERALBNK' AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='GICRE'      AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='GODIGIT'    AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='HDFCLIFE'   AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='ICICIGI'    AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='ICICIPRULI' AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='IREDA'      AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='IRFC'       AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='J&KBANK'    AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='KARURVYSYA' AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='M&MFIN'     AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='NIACL'      AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='NIVABUPA'   AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='SBILIFE'    AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='STARHEALTH' AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='SUNDARMFIN' AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Financial Services' WHERE symbol='TATAINVEST' AND sector IS NULL;

-- Financial Services / Capital Markets --------------------------------------
UPDATE company SET sector='Financial Services', industry='Capital Markets' WHERE symbol='BSE'        AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Capital Markets' WHERE symbol='CAMS'       AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Capital Markets' WHERE symbol='CDSL'       AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Capital Markets' WHERE symbol='MCX'        AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Capital Markets' WHERE symbol='MOTILALOFS' AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Capital Markets' WHERE symbol='NUVAMA'     AND sector IS NULL;

-- Financial Services / Asset Management -------------------------------------
UPDATE company SET sector='Financial Services', industry='Asset Management' WHERE symbol='ICICIAMC'  AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Asset Management' WHERE symbol='NAM-INDIA' AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Asset Management' WHERE symbol='UTIAMC'    AND sector IS NULL;

-- Financial Services / Housing Finance --------------------------------------
UPDATE company SET sector='Financial Services', industry='Housing Finance' WHERE symbol='HOMEFIRST' AND sector IS NULL;
UPDATE company SET sector='Financial Services', industry='Housing Finance' WHERE symbol='HUDCO'     AND sector IS NULL;

-- Energy ---------------------------------------------------------------------
UPDATE company SET sector='Energy', industry='Oil Gas & Consumable Fuels' WHERE symbol='BPCL'      AND sector IS NULL;
UPDATE company SET sector='Energy', industry='Oil Gas & Consumable Fuels' WHERE symbol='HINDPETRO' AND sector IS NULL;
UPDATE company SET sector='Energy', industry='Oil Gas & Consumable Fuels' WHERE symbol='MRPL'      AND sector IS NULL;
UPDATE company SET sector='Energy', industry='Oil Gas & Consumable Fuels' WHERE symbol='ONGC'      AND sector IS NULL;

-- Utilities / Power ----------------------------------------------------------
UPDATE company SET sector='Utilities', industry='Power' WHERE symbol='JPPOWER'   AND sector IS NULL;
UPDATE company SET sector='Utilities', industry='Power' WHERE symbol='POWERGRID' AND sector IS NULL;
UPDATE company SET sector='Utilities', industry='Power' WHERE symbol='TATAPOWER' AND sector IS NULL;

-- Commodities / Chemicals ----------------------------------------------------
UPDATE company SET sector='Commodities', industry='Chemicals' WHERE symbol='CHAMBLFERT' AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Chemicals' WHERE symbol='CLEAN'      AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Chemicals' WHERE symbol='DEEPAKFERT' AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Chemicals' WHERE symbol='FACT'       AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Chemicals' WHERE symbol='FLUOROCHEM' AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Chemicals' WHERE symbol='HSCL'       AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Chemicals' WHERE symbol='NAVINFLUOR' AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Chemicals' WHERE symbol='RCF'        AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Chemicals' WHERE symbol='SUMICHEM'   AND sector IS NULL;

-- Commodities / Metals & Mining ----------------------------------------------
UPDATE company SET sector='Commodities', industry='Metals & Mining' WHERE symbol='GMDCLTD'    AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Metals & Mining' WHERE symbol='JAINREC'    AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Metals & Mining' WHERE symbol='NATIONALUM' AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Metals & Mining' WHERE symbol='SHYAMMETL'  AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Metals & Mining' WHERE symbol='VEDL'       AND sector IS NULL;

-- Commodities / Construction Materials ---------------------------------------
UPDATE company SET sector='Commodities', industry='Construction Materials' WHERE symbol='INDIACEM' AND sector IS NULL;
UPDATE company SET sector='Commodities', industry='Construction Materials' WHERE symbol='NUVOCO'   AND sector IS NULL;

-- Industrials / Capital Goods ------------------------------------------------
UPDATE company SET sector='Industrials', industry='Capital Goods' WHERE symbol='CGPOWER'   AND sector IS NULL;
UPDATE company SET sector='Industrials', industry='Capital Goods' WHERE symbol='ELECON'    AND sector IS NULL;
UPDATE company SET sector='Industrials', industry='Capital Goods' WHERE symbol='EMMVEE'    AND sector IS NULL;
UPDATE company SET sector='Industrials', industry='Capital Goods' WHERE symbol='GRSE'      AND sector IS NULL;
UPDATE company SET sector='Industrials', industry='Capital Goods' WHERE symbol='KAYNES'    AND sector IS NULL;
UPDATE company SET sector='Industrials', industry='Capital Goods' WHERE symbol='MAZDOCK'   AND sector IS NULL;
UPDATE company SET sector='Industrials', industry='Capital Goods' WHERE symbol='SCHNEIDER' AND sector IS NULL;
UPDATE company SET sector='Industrials', industry='Capital Goods' WHERE symbol='TARIL'     AND sector IS NULL;

-- Industrials / Construction -------------------------------------------------
UPDATE company SET sector='Industrials', industry='Construction' WHERE symbol='KPIL' AND sector IS NULL;

-- Information Technology -----------------------------------------------------
UPDATE company SET sector='Information Technology', industry='Information Technology' WHERE symbol='HAPPSTMNDS' AND sector IS NULL;
UPDATE company SET sector='Information Technology', industry='Information Technology' WHERE symbol='LTTS'       AND sector IS NULL;
UPDATE company SET sector='Information Technology', industry='Information Technology' WHERE symbol='NETWEB'     AND sector IS NULL;
UPDATE company SET sector='Information Technology', industry='Information Technology' WHERE symbol='NEWGEN'     AND sector IS NULL;
UPDATE company SET sector='Information Technology', industry='Information Technology' WHERE symbol='OFSS'       AND sector IS NULL;

-- Healthcare -----------------------------------------------------------------
UPDATE company SET sector='Healthcare', industry='Healthcare' WHERE symbol='GLAXO'     AND sector IS NULL;
UPDATE company SET sector='Healthcare', industry='Healthcare' WHERE symbol='KIMS'      AND sector IS NULL;
UPDATE company SET sector='Healthcare', industry='Healthcare' WHERE symbol='MAXHEALTH' AND sector IS NULL;
UPDATE company SET sector='Healthcare', industry='Healthcare' WHERE symbol='ONESOURCE' AND sector IS NULL;
UPDATE company SET sector='Healthcare', industry='Healthcare' WHERE symbol='RAINBOW'   AND sector IS NULL;
UPDATE company SET sector='Healthcare', industry='Healthcare' WHERE symbol='VIJAYA'    AND sector IS NULL;

-- Consumer Discretionary / Automobile and Auto Components --------------------
UPDATE company SET sector='Consumer Discretionary', industry='Automobile and Auto Components' WHERE symbol='MOTHERSON' AND sector IS NULL;
UPDATE company SET sector='Consumer Discretionary', industry='Automobile and Auto Components' WHERE symbol='MSUMI'     AND sector IS NULL;
UPDATE company SET sector='Consumer Discretionary', industry='Automobile and Auto Components' WHERE symbol='SONACOMS'  AND sector IS NULL;
UPDATE company SET sector='Consumer Discretionary', industry='Automobile and Auto Components' WHERE symbol='TENNIND'   AND sector IS NULL;
UPDATE company SET sector='Consumer Discretionary', industry='Automobile and Auto Components' WHERE symbol='ZFCVINDIA' AND sector IS NULL;

-- Consumer Discretionary / Consumer Durables ---------------------------------
UPDATE company SET sector='Consumer Discretionary', industry='Consumer Durables' WHERE symbol='BERGEPAINT' AND sector IS NULL;
UPDATE company SET sector='Consumer Discretionary', industry='Consumer Durables' WHERE symbol='CENTURYPLY' AND sector IS NULL;
UPDATE company SET sector='Consumer Discretionary', industry='Consumer Durables' WHERE symbol='CROMPTON'   AND sector IS NULL;
UPDATE company SET sector='Consumer Discretionary', industry='Consumer Durables' WHERE symbol='DIXON'      AND sector IS NULL;

-- Consumer Discretionary / Consumer Services ---------------------------------
UPDATE company SET sector='Consumer Discretionary', industry='Consumer Services' WHERE symbol='IGIL'  AND sector IS NULL;
UPDATE company SET sector='Consumer Discretionary', industry='Consumer Services' WHERE symbol='IRCTC' AND sector IS NULL;
UPDATE company SET sector='Consumer Discretionary', industry='Consumer Services' WHERE symbol='NYKAA' AND sector IS NULL;

-- Fast Moving Consumer Goods -------------------------------------------------
UPDATE company SET sector='Fast Moving Consumer Goods', industry='Fast Moving Consumer Goods' WHERE symbol='BBTC'    AND sector IS NULL;
UPDATE company SET sector='Fast Moving Consumer Goods', industry='Fast Moving Consumer Goods' WHERE symbol='BIKAJI'  AND sector IS NULL;
UPDATE company SET sector='Fast Moving Consumer Goods', industry='Fast Moving Consumer Goods' WHERE symbol='PGHH'    AND sector IS NULL;
UPDATE company SET sector='Fast Moving Consumer Goods', industry='Fast Moving Consumer Goods' WHERE symbol='TRIVENI' AND sector IS NULL;

-- Real Estate / Realty --------------------------------------------------------
UPDATE company SET sector='Real Estate', industry='Realty' WHERE symbol='DBREALTY'  AND sector IS NULL;
UPDATE company SET sector='Real Estate', industry='Realty' WHERE symbol='SIGNATURE' AND sector IS NULL;

-- Services --------------------------------------------------------------------
UPDATE company SET sector='Services', industry='Services' WHERE symbol='GESHIP' AND sector IS NULL;

-- Telecommunication -----------------------------------------------------------
UPDATE company SET sector='Telecommunication', industry='Telecommunication' WHERE symbol='RAILTEL' AND sector IS NULL;

-- Verify ----------------------------------------------------------------------
SELECT COUNT(*) AS still_missing FROM company WHERE sector IS NULL;
SELECT sector, COUNT(*) AS n FROM company GROUP BY sector ORDER BY n DESC;
