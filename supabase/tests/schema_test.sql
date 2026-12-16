-- What the schema promises (supabase/migrations): who can read and write what, and that the
-- ledger can only grow, with every entry chained to the one before. Run: supabase test db
begin;
create extension if not exists pgtap with schema extensions;
select plan(49);

insert into auth.users (id, email) values
  ('00000000-0000-4000-8000-00000000000a', 'member@example.com'),
  ('00000000-0000-4000-8000-00000000000b', 'stranger@example.com');
insert into private.members (user_id) values ('00000000-0000-4000-8000-00000000000a');

select is_empty(
  $$ select c.oid::regclass::text from pg_class c join pg_namespace n on n.oid = c.relnamespace
     where n.nspname in ('public', 'private') and c.relkind = 'r' and not c.relrowsecurity $$,
  'every table has row-level security'
);
select is_empty(
  $$ select c.oid::regclass::text from pg_class c join pg_namespace n on n.oid = c.relnamespace
     where n.nspname in ('public', 'private') and c.relkind = 'r'
       and has_table_privilege('anon', c.oid, 'select, insert, update, delete, truncate') $$,
  'anon is granted nothing on any table'
);
select ok(
  not has_function_privilege('anon', 'public.ledger_check()', 'execute')
  and not has_function_privilege('anon', 'private.is_member()', 'execute'),
  'or on any function'
);

-- the daily job (secret key)
set local role service_role;
select lives_ok(
  $$ insert into public.prices (session, close_usd, usd_per_gbp, sources)
     values ('2026-12-14', 175.02, 1.2681, '{yahoo,tiingo}') $$,
  'the daily job publishes prices'
);
select lives_ok(
  $$ insert into public.prices (session, close_usd, usd_per_gbp, sources)
     values ('2026-12-14', 175.03, 1.2681, '{tiingo,yahoo,alpaca}')
     on conflict (session) do update set close_usd = excluded.close_usd,
       usd_per_gbp = excluded.usd_per_gbp, sources = excluded.sources $$,
  'and corrects them'
);
select throws_ok(
  $$ insert into public.prices (session, close_usd, sources)
     values ('2026-12-15', 176.00, '{yahoo}') $$,
  '23514', null, 'a close needs two sources that agree'
);
select lives_ok(
  $$ insert into public.status (as_of, checked_at, stale) values ('2026-12-14', now(), false) $$,
  'and its status'
);
select lives_ok(
  $$ insert into public.ledger
       (decided_on, config, model_version, target_pct, position_pct, inputs_sha256)
     values ('2026-12-04', 'routed', 'v1', 100, 100, repeat('a', 64)),
            ('2026-12-11', 'routed', 'v1', 75, 100, repeat('b', 64)) $$,
  'and appends to the ledger'
);
select lives_ok(
  $$ insert into public.ledger (id, recorded_at, decided_on, config, model_version,
                                inputs_sha256, prev_hash, hash)
     values (99, '2000-01-01', '2026-12-18', 'routed', 'v1', repeat('c', 64), 'x', 'y') $$,
  'a writer may send its own number, time and hashes'
);
select results_eq(
  $$ select id, recorded_at = now(), prev_hash = (select hash from public.ledger where id = 2)
     from public.ledger where decided_on = '2026-12-18' $$,
  $$ values (3::bigint, true, true) $$,
  'but the ledger replaces them'
);
select ok(
  (select bool_and(l.prev_hash = coalesce(p.hash, repeat('0', 64))
                   and l.hash = private.ledger_hash(l))
   from public.ledger l left join public.ledger p on p.id = l.id - 1),
  'each entry chains to the one before'
);
select results_eq(
  $$ select entries, intact from public.ledger_check() $$,
  $$ values (3::bigint, true) $$,
  'the chain checks out'
);
select throws_ok(
  $$ insert into public.ledger (decided_on, config, model_version, inputs_sha256)
     values ('2026-12-11', 'routed', 'v1', repeat('d', 64)) $$,
  '23505', null, 'one decision per date and configuration'
);
select throws_ok(
  $$ update public.ledger set target_pct = 0 $$,
  '42501', null, 'the daily job cannot change the ledger'
);
select throws_ok($$ delete from public.ledger $$, '42501', null, 'or delete from it');
select lives_ok(
  $$ insert into public.alerts (kind, key, message, delivered)
     values ('data', 'data:test:2026-12-14', 'test', true),
            ('rule', 'rule:1:stop_loss:2026-12-14', 'test', false),
            ('rule', 'rule:1:stop_loss:2026-12-14', 'test', false) $$,
  'the daily job logs alerts, and failed attempts'
);
select throws_ok(
  $$ insert into public.alerts (kind, key, message, delivered)
     values ('data', 'data:test:2026-12-14', 'test', true) $$,
  '23505', null, 'an alert is delivered once per key'
);
select throws_ok(
  $$ insert into public.alerts (kind, key, message, delivered)
     values ('decision', 'decision:2026-12-14', 'test', true) $$,
  '23514', null, 'and has a known kind'
);
select throws_ok($$ delete from public.alerts $$, '42501', null, 'but cannot delete them');

-- the member, signed in with both factors (the API sets the token's claims the same way)
set local role authenticated;
set local request.jwt.claims = '{"sub": "00000000-0000-4000-8000-00000000000a", "aal": "aal2"}';
select lives_ok(
  $$ insert into public.lots (bought_on, shares, price_usd, stop_loss_pct)
     values ('2024-03-01', 10, 822.79, 20) $$,
  'a member records a lot'
);
select results_eq(
  $$ select user_id::text, shares from public.lots $$,
  $$ values ('00000000-0000-4000-8000-00000000000a', 10::numeric) $$,
  'as their own'
);
select lives_ok($$ update public.lots set note = 'first lot' $$, 'and edits it');
select is((select note from public.lots), 'first lot', 'the edit is saved');
select lives_ok(
  $$ insert into public.settings (cgt_rate_pct) values (18) $$,
  'a member saves their tax settings'
);
select is((select count(*)::int from public.prices), 1, 'a member reads the prices');
select is((select count(*)::int from public.ledger), 3, 'and the ledger');
select results_eq(
  $$ select entries, intact from public.ledger_check() $$,
  $$ values (3::bigint, true) $$,
  'and can check it'
);
select is((select count(*)::int from public.alerts), 3, 'and the alerts');
select throws_ok(
  $$ insert into public.prices (session, close_usd, sources)
     values ('2026-12-15', 1, '{yahoo,tiingo}') $$,
  '42501', null, 'but cannot publish prices'
);
select throws_ok(
  $$ insert into public.ledger (decided_on, config, model_version, inputs_sha256)
     values ('2026-12-25', 'routed', 'v1', repeat('e', 64)) $$,
  '42501', null, 'or write to the ledger'
);
select throws_ok(
  $$ insert into public.lots (user_id, bought_on, shares, price_usd)
     values ('00000000-0000-4000-8000-00000000000b', '2024-03-01', 1, 1) $$,
  '42501', null, 'or record a lot for someone else'
);
select throws_ok(
  $$ insert into public.lots (bought_on, shares, price_usd) values ('2024-03-01', 0, 1) $$,
  '23514', null, 'a lot needs shares'
);
select throws_ok(
  $$ insert into public.lots (bought_on, shares, price_usd, sold_on)
     values ('2024-03-01', 1, 1, '2024-04-01') $$,
  '23514', null, 'and a sale needs its price'
);

-- the member, with only their password
set local request.jwt.claims = '{"sub": "00000000-0000-4000-8000-00000000000a", "aal": "aal1"}';
select is_empty(
  $$ select id from public.lots $$, 'a member without their second factor sees no lots'
);
select throws_ok(
  $$ insert into public.lots (bought_on, shares, price_usd) values ('2024-03-01', 1, 1) $$,
  '42501', null, 'and cannot record one'
);

-- someone signed in who is not a member
set local request.jwt.claims = '{"sub": "00000000-0000-4000-8000-00000000000b", "aal": "aal2"}';
select is_empty($$ select id from public.lots $$, 'a signed-in stranger sees no lots');
select is_empty($$ select session from public.prices $$, 'or prices');
select is_empty($$ select id from public.ledger $$, 'or ledger');
select throws_ok(
  $$ insert into public.lots (bought_on, shares, price_usd) values ('2024-03-01', 1, 1) $$,
  '42501', null, 'and cannot record a lot'
);
select lives_ok($$ delete from public.lots $$, 'their delete runs');
set local request.jwt.claims = '{"sub": "00000000-0000-4000-8000-00000000000a", "aal": "aal2"}';
select is((select count(*)::int from public.lots), 1, 'but leaves the member''s lot alone');

-- signed out
set local role anon;
set local request.jwt.claims = '{"role": "anon"}';
select throws_ok($$ select * from public.lots $$, '42501', null, 'signed out: no lots');
select throws_ok($$ select * from public.prices $$, '42501', null, 'no prices');
select throws_ok($$ select * from public.ledger_check() $$, '42501', null, 'no ledger check');

-- the database owner
reset role;
select throws_ok(
  $$ update public.ledger set target_pct = 0 $$,
  'P0001', 'public.ledger is append-only', 'even the owner cannot change the ledger'
);
select throws_ok(
  $$ delete from public.ledger $$,
  'P0001', 'public.ledger is append-only', 'or delete from it'
);
select throws_ok(
  $$ truncate public.ledger $$,
  'P0001', 'public.ledger is append-only', 'or empty it'
);
select throws_ok(
  $$ update public.alerts set delivered = false $$,
  'P0001', 'public.alerts is append-only', 'the alert log is append-only too'
);
alter table public.ledger disable trigger ledger_append_only;
update public.ledger set target_pct = 0 where id = 2;
select results_eq(
  $$ select entries, intact from public.ledger_check() $$,
  $$ values (1::bigint, false) $$,
  'an entry changed behind the triggers breaks the chain'
);

select * from finish();
rollback;
