-- The database behind the private website (PLAN.md §5, §7.8, §8 and §9).
--
-- One person uses the site. They sign in with Supabase Auth, with their password and then a
-- code from an authenticator app (TOTP), and once their account exists sign-ups are switched
-- off. The member list below guards every table as well, so an account that should not exist
-- sees nothing, and neither does a member who has only given the password. The site uses the
-- publishable key: role anon before sign-in, authenticated after. The daily job uses the
-- secret key: role service_role, which bypasses row-level security, so its grants are all it
-- can do.
--
-- Every table has row-level security, and the last section of this file is the only place
-- privileges are given: it first takes away whatever a project grants by default.

-- --- helpers the API cannot reach --------------------------------------------------------

create schema private;

-- who may use the site: add your own account once it exists (README, "Website")
create table private.members (
  user_id uuid primary key references auth.users (id) on delete cascade,
  added_at timestamptz not null default now()
);
alter table private.members enable row level security;

-- a member, signed in with both factors: Supabase puts aal2 in the token once the
-- authenticator's code is verified
create function private.is_member() returns boolean
language sql stable security definer set search_path = ''
as $$
  select coalesce((select auth.jwt() ->> 'aal'), '') = 'aal2'
    and exists (select 1 from private.members m where m.user_id = (select auth.uid()))
$$;

create function private.touch() returns trigger
language plpgsql set search_path = ''
as $$
begin
  new.updated_at := now();
  return new;
end
$$;

create function private.refuse_change() returns trigger
language plpgsql set search_path = ''
as $$
begin
  raise exception 'public.% is append-only', tg_table_name;
end
$$;

-- --- your lots and settings --------------------------------------------------------------

-- Shares and prices are as you bought them, and the site and the daily job apply later splits
-- (public.splits). The rules are percentages, so splits do not change them.
create table public.lots (
  id bigint generated always as identity primary key,
  user_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  account text not null default 'taxable' check (account in ('taxable', 'isa', 'pension')),
  bought_on date not null check (bought_on >= date '1999-01-22'), -- the first NVDA session
  shares numeric not null check (shares > 0),
  price_usd numeric not null check (price_usd > 0),
  fees_gbp numeric not null default 0 check (fees_gbp >= 0),
  usd_per_gbp numeric check (usd_per_gbp > 0), -- the rate you got, else the FRED rate
  stop_loss_pct numeric check (stop_loss_pct > 0 and stop_loss_pct < 100),
  trailing_stop_pct numeric check (trailing_stop_pct > 0 and trailing_stop_pct < 100),
  take_profit_pct numeric check (take_profit_pct > 0),
  sold_on date,
  sold_price_usd numeric check (sold_price_usd > 0),
  sold_fees_gbp numeric not null default 0 check (sold_fees_gbp >= 0),
  sold_usd_per_gbp numeric check (sold_usd_per_gbp > 0),
  note text not null default '' check (char_length(note) <= 500),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  constraint lots_sale_complete check ((sold_on is null) = (sold_price_usd is null)),
  constraint lots_sold_after_bought check (sold_on is null or sold_on >= bought_on)
);
create index lots_user on public.lots (user_id);
create trigger lots_touch before update on public.lots
  for each row execute function private.touch();
alter table public.lots enable row level security;
create policy lots_own on public.lots for all to authenticated
  using (user_id = (select auth.uid()) and (select private.is_member()))
  with check (user_id = (select auth.uid()) and (select private.is_member()));

-- UK capital gains tax on shares, 2026/27: 18% or 24%, with a £3,000 allowance (PLAN.md §6.4)
create table public.settings (
  user_id uuid primary key default auth.uid() references auth.users (id) on delete cascade,
  cgt_rate_pct numeric not null default 24 check (cgt_rate_pct >= 0 and cgt_rate_pct <= 100),
  cgt_allowance_gbp numeric not null default 3000 check (cgt_allowance_gbp >= 0),
  updated_at timestamptz not null default now()
);
create trigger settings_touch before update on public.settings
  for each row execute function private.touch();
alter table public.settings enable row level security;
create policy settings_own on public.settings for all to authenticated
  using (user_id = (select auth.uid()) and (select private.is_member()))
  with check (user_id = (select auth.uid()) and (select private.is_member()));

-- --- what the daily job publishes (personal use only: members can read it) ---------------

-- NVDA's closes as traded that day: the site divides each by the ratios of the splits after it
create table public.prices (
  session date primary key,
  close_usd numeric not null check (close_usd > 0),
  usd_per_gbp numeric check (usd_per_gbp > 0), -- FRED DEXUSUK, noon in New York
  sources text[] not null check (cardinality(sources) >= 2), -- the sources whose closes agreed
  published_at timestamptz not null default now()
);

create table public.splits (
  ex_date date primary key,
  ratio numeric not null check (ratio > 0), -- shares after the split per share before
  published_at timestamptz not null default now()
);

-- the latest run: one row
create table public.status (
  id smallint primary key default 1 check (id = 1),
  as_of date, -- the latest session whose data passed every check
  checked_at timestamptz not null,
  stale boolean not null,
  message text not null default '',
  summary jsonb not null default '{}' check (jsonb_typeof(summary) = 'object'),
  published_at timestamptz not null default now()
);

alter table public.prices enable row level security;
alter table public.splits enable row level security;
alter table public.status enable row level security;
create policy prices_members on public.prices for select to authenticated
  using ((select private.is_member()));
create policy splits_members on public.splits for select to authenticated
  using ((select private.is_member()));
create policy status_members on public.status for select to authenticated
  using ((select private.is_member()));

-- --- the ledger: every weekly decision, append-only and hash-chained (PLAN.md §7.8) ------

-- The trigger numbers each entry and chains it to the one before, so a writer cannot choose
-- the number, the time or the hashes. Each hash covers the entry and the previous hash.
-- public.ledger_check() recomputes the chain, and the daily job anchors its head in the
-- ledger branch of the repository.
create table public.ledger (
  id bigint primary key,
  recorded_at timestamptz not null,
  decided_on date not null, -- the session after whose close the decision was made
  config text not null, -- what decided: the routed configuration, or one run alongside it
  model_version text not null,
  target_pct smallint check (target_pct in (0, 25, 50, 75, 100)),
  position_pct smallint check (position_pct in (0, 25, 50, 75, 100)),
  inputs_sha256 text not null check (inputs_sha256 ~ '^[0-9a-f]{64}$'),
  details jsonb not null default '{}' check (jsonb_typeof(details) = 'object'),
  prev_hash text not null,
  hash text not null unique,
  unique (decided_on, config)
);

create function private.ledger_hash(entry public.ledger) returns text
language sql stable set search_path = ''
as $$
  select encode(sha256(convert_to(jsonb_build_object(
    'id', entry.id,
    'recorded_at', to_char(entry.recorded_at at time zone 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US"Z"'),
    'decided_on', to_char(entry.decided_on, 'YYYY-MM-DD'),
    'config', entry.config,
    'model_version', entry.model_version,
    'target_pct', entry.target_pct,
    'position_pct', entry.position_pct,
    'inputs_sha256', entry.inputs_sha256,
    'details', entry.details,
    'prev_hash', entry.prev_hash
  )::text, 'UTF8')), 'hex')
$$;

create function private.chain_ledger() returns trigger
language plpgsql set search_path = ''
as $$
declare
  previous_entry public.ledger;
begin
  perform pg_advisory_xact_lock(hashtext('public.ledger'));  -- one writer at a time
  select * into previous_entry from public.ledger l order by l.id desc limit 1;
  new.id := coalesce(previous_entry.id, 0) + 1;
  new.recorded_at := now();
  new.prev_hash := coalesce(previous_entry.hash, repeat('0', 64));
  new.hash := private.ledger_hash(new);
  return new;
end
$$;

create trigger ledger_chain before insert on public.ledger
  for each row execute function private.chain_ledger();
create trigger ledger_append_only before update or delete on public.ledger
  for each row execute function private.refuse_change();
create trigger ledger_no_truncate before truncate on public.ledger
  for each statement execute function private.refuse_change();
alter table public.ledger enable row level security;
create policy ledger_members on public.ledger for select to authenticated
  using ((select private.is_member()));

-- how many entries chain correctly from the first, whether all do, and the last good hash
create function public.ledger_check()
returns table (entries bigint, intact boolean, head text)
language plpgsql stable set search_path = ''
as $$
declare
  entry public.ledger;
begin
  entries := 0;
  intact := true;
  head := repeat('0', 64);
  for entry in select * from public.ledger l order by l.id loop
    if entry.id <> entries + 1 or entry.prev_hash <> head
        or entry.hash <> private.ledger_hash(entry) then
      intact := false;
      exit;
    end if;
    entries := entries + 1;
    head := entry.hash;
  end loop;
  return next;
end
$$;

-- --- alerts sent to your phone: append-only ----------------------------------------------

-- Each alert has a key, such as rule:<lot>:<rule>:<session>. The daily job tries again on its
-- next run until one attempt is delivered, and logs a failed attempt only once per key.
create table public.alerts (
  id bigint generated always as identity primary key,
  sent_at timestamptz not null default now(),
  kind text not null check (kind in ('rule', 'weekly', 'event', 'data', 'error')),
  key text not null check (char_length(key) between 1 and 200),
  lot_id bigint, -- no foreign key: deleting a lot must not touch the log
  message text not null check (char_length(message) <= 4096),
  delivered boolean not null
);
create unique index alerts_delivered_once on public.alerts (key) where delivered;
create index alerts_sent_at on public.alerts (sent_at);
create trigger alerts_append_only before update or delete on public.alerts
  for each row execute function private.refuse_change();
create trigger alerts_no_truncate before truncate on public.alerts
  for each statement execute function private.refuse_change();
alter table public.alerts enable row level security;
create policy alerts_members on public.alerts for select to authenticated
  using ((select private.is_member()));

-- --- privileges: everything the API roles can do -----------------------------------------

revoke all on all tables in schema public, private from anon, authenticated, service_role;
revoke all on all sequences in schema public, private from anon, authenticated, service_role;
revoke all on all functions in schema private from public, anon, authenticated, service_role;
revoke all on function public.ledger_check() from public, anon, authenticated, service_role;

grant usage on schema private to authenticated, service_role;
grant execute on function private.is_member() to authenticated;
grant execute on function private.ledger_hash(public.ledger), public.ledger_check()
  to authenticated, service_role;

-- you, signed in: your own lots and settings, and what the daily job publishes
grant select, insert, update, delete on public.lots, public.settings to authenticated;
grant select on public.prices, public.splits, public.status, public.ledger, public.alerts
  to authenticated;

-- the daily job: reads your lots and settings to check your rules, publishes the rest, and
-- can only add to the ledger and the alert log
grant select on public.lots, public.settings to service_role;
grant select, insert, update, delete on public.prices, public.splits, public.status
  to service_role;
grant select, insert on public.ledger, public.alerts to service_role;
