import duckdb
c = duckdb.connect("work/s05_d1.duckdb", read_only=True); c.execute("SET threads=4")
q = lambda s: print(c.execute(s).fetchall())
q("""SELECT count(*), sum(d.cust), sum(least(d.cust, m.mcc)), sum((d.cust > m.mcc)::INT), (SELECT sum(mcc) FROM mcc WHERE fips LIKE '12%')
     FROM d1 d JOIN mcc m USING (fips) WHERE d.ts = TIMESTAMP '2017-09-11 19:00:00' AND d.fips LIKE '12%'""")
q("""SELECT d.fips, d.county, d.cust, m.mcc FROM d1 d JOIN mcc m USING (fips)
     WHERE d.ts = TIMESTAMP '2017-09-11 19:00:00' AND d.fips LIKE '12%' ORDER BY d.cust DESC LIMIT 5""")
q("SELECT ts FROM d1 WHERE file_year = 2018 AND (minute(ts) % 15 <> 0 OR second(ts) <> 0) LIMIT 4")
q("SELECT file_year, count(*) FROM d1 WHERE month(ts) = 12 AND day(ts) = 31 GROUP BY 1 ORDER BY 1")
