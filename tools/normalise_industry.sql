-- Collapse singleton industry labels into their dominant equivalents, then
-- report the rows still missing an industry.
--
-- Same reasoning as the sector pass: a label with one member is a category the
-- model cannot learn from, and it also hides that company's similarity to its
-- real peers. These five are pure naming variants of categories that already
-- exist with dozens of members.

USE Stock_market_new_data;

-- "Industrial Goods" is what Capital Goods is called elsewhere in the table.
UPDATE company SET industry='Capital Goods' WHERE industry='Industrial Goods';

-- A lone "Pharmaceuticals" beside 49 rows of "Healthcare".
UPDATE company SET industry='Healthcare' WHERE industry='Pharmaceuticals';

-- "Diversified Financial Services" beside 85 rows of "Financial Services".
UPDATE company SET industry='Financial Services' WHERE industry='Diversified Financial Services';

-- "Real Estate" beside 11 rows of "Realty" -- NSE's own label is Realty.
UPDATE company SET industry='Realty' WHERE industry='Real Estate';

-- "Textiles, Apparel & Luxury Goods" beside 5 rows of "Textiles".
UPDATE company SET industry='Textiles' WHERE industry='Textiles, Apparel & Luxury Goods';

-- Which rows still have no industry, and what sector they sit in. Sector is now
-- reliable, so it is the best guide for filling these in.
SELECT symbol, sector, scrip_code
FROM company
WHERE industry IS NULL OR industry=''
ORDER BY sector, symbol;

SELECT industry, COUNT(*) AS n FROM company GROUP BY industry ORDER BY n DESC;
