-- Made-up data for the website's end-to-end test (web/e2e/site.spec.ts), loaded by CI into a
-- local copy of the database: psql -v member_id=<the test user's id> -f web/e2e/seed.sql
-- None of it is real: the closes follow a sine wave, with a 4-for-1 split on 2 Mar 2026.
--
-- Each statement runs on its own, so the ledger's entries get different times.

\set ON_ERROR_STOP on

insert into private.members (user_id) values (:'member_id');

-- closes in today's shares are 100 + 20 sin(n / 15) + 0.05 n on the nth weekday from
-- 2 Jun 2025, at most about 140; before the split they traded at four times that
insert into public.prices (session, close_usd, usd_per_gbp, sources)
select
  s.session,
  round(
    ((100 + 20 * sin(s.n / 15) + 0.05 * s.n)
      * case when s.session < date '2026-03-02' then 4 else 1 end)::numeric,
    2
  ),
  case when s.session <= date '2026-12-04' then 1.25 end, -- FRED lags by a few days
  array['tiingo', 'yahoo']
from (
  select d::date as session, (row_number() over (order by d) - 1)::double precision as n
  from generate_series(date '2025-06-02', date '2026-12-08', interval '1 day') as d
  where extract(isodow from d) < 6
) as s;

-- then the year's high, and a fall of 6.25% from it
insert into public.prices (session, close_usd, usd_per_gbp, sources) values
  ('2026-12-09', 152, null, array['tiingo', 'yahoo']),
  ('2026-12-10', 160, null, array['tiingo', 'yahoo', 'alpaca']),
  ('2026-12-11', 150, null, array['tiingo', 'yahoo']);

insert into public.splits (ex_date, ratio) values ('2026-03-02', 4);

-- five weekly forecasts; the trigger numbers, stamps and chains them. The 13 weeks of the first
-- two are over, so the status below says what followed them. In these closes the lowest after
-- both is 97.66 on 8 Oct 2026: 28% below the 134.90 of 10 Aug, the trade after 7 Aug's
-- forecast, but only 16% below the 116.32 of 7 Sep, the trade after 4 Sep's.
insert into public.ledger (decided_on, config, model_version, inputs_sha256, details) values (
  '2026-08-07', 'no-edge', 'y_dd-r97-abcdef123456',
  encode(sha256(convert_to('made-up inputs for 2026-08-07', 'UTF8')), 'hex'),
  '{"p_dd": 0.22, "features": {}, "refit": 97, "valid_until": "2027-01-08", "reference_difference": 0}'
);
insert into public.ledger (decided_on, config, model_version, inputs_sha256, details) values (
  '2026-09-04', 'no-edge', 'y_dd-r97-abcdef123456',
  encode(sha256(convert_to('made-up inputs for 2026-09-04', 'UTF8')), 'hex'),
  '{"p_dd": 0.20, "features": {}, "refit": 97, "valid_until": "2027-01-08", "reference_difference": 0}'
);
insert into public.ledger (decided_on, config, model_version, inputs_sha256, details) values (
  '2026-11-27', 'no-edge', 'y_dd-r97-abcdef123456',
  encode(sha256(convert_to('made-up inputs for 2026-11-27', 'UTF8')), 'hex'),
  '{"p_dd": 0.19, "features": {}, "refit": 97, "valid_until": "2027-01-08", "reference_difference": 0}'
);
insert into public.ledger (decided_on, config, model_version, inputs_sha256, details) values (
  '2026-12-04', 'no-edge', 'y_dd-r97-abcdef123456',
  encode(sha256(convert_to('made-up inputs for 2026-12-04', 'UTF8')), 'hex'),
  '{"p_dd": 0.21, "features": {}, "refit": 97, "valid_until": "2027-01-08", "reference_difference": 0}'
);
insert into public.ledger (decided_on, config, model_version, inputs_sha256, details) values (
  '2026-12-11', 'no-edge', 'y_dd-r97-abcdef123456',
  encode(sha256(convert_to('made-up inputs for 2026-12-11', 'UTF8')), 'hex'),
  '{"p_dd": 0.23, "features": {}, "refit": 97, "valid_until": "2027-01-08", "reference_difference": 0}'
);

insert into public.alerts (kind, key, message, delivered) values (
  'weekly', 'weekly:2026-12-04',
  E'NVDA, the week to Fri 04 Dec 2026.\nChance of a fall of more than 20% from its peak within '
  '13 weeks: 21%. (Made-up data for the test.)',
  true
);
insert into public.alerts (kind, key, message, delivered) values (
  'weekly', 'weekly:2026-12-11',
  E'NVDA, the week to Fri 11 Dec 2026.\nChance of a fall of more than 20% from its peak within '
  '13 weeks: 23%. (Made-up data for the test.)',
  false
);

-- what the daily job publishes after each run (research/nvtrack/live/daily.py)
insert into public.status (id, as_of, checked_at, stale, message, summary) values (
  1, '2026-12-11', now(), false, 'Up to date with the close on Fri 11 Dec 2026.',
  '{
    "expected": "2026-12-11",
    "missing": {},
    "held": {},
    "sources": {
      "tiingo": {"ok": true, "failures": 0},
      "yahoo": {"ok": true, "failures": 0},
      "alpaca": {"ok": true, "failures": 0}
    },
    "risk": {
      "session": "2026-12-11", "close_usd": 150, "volatility": 0.48,
      "from_high": -0.0625, "high_usd": 160, "high_on": "2026-12-10"
    },
    "forecast": {
      "decided_on": "2026-12-11", "p_dd": 0.23, "features": {},
      "model_version": "y_dd-r97-abcdef123456", "refit": 97,
      "valid_until": "2027-01-08", "reference_difference": 0
    },
    "frequencies": {
      "y_up": 0.58, "y_dd": 0.31, "weeks": 1442, "first": "1999-01-29", "last": "2026-09-11"
    },
    "outcomes": {
      "2026-08-07": {"fell": true, "ends": "2026-11-09"},
      "2026-09-04": {"fell": false, "ends": "2026-12-07"}
    },
    "model": {
      "version": "y_dd-r97-abcdef123456", "refit": 97, "first_forecast": "2026-01-09",
      "next_refit": "2027-01-08", "refit_due": false
    },
    "alerts": {"sent": 1, "failed": 1, "already_sent": 0},
    "ledger": {"entries": 5, "recorded": 1}
  }'
);
