-- ============================================================
-- Enable RLS on every table containing user data.
-- Why: this is the LAST line of defense. Even if a bug in FastAPI
-- service logic accidentally queried another user's farm_id, Postgres
-- itself refuses to return rows that don't belong to the requester.
-- ============================================================

alter table public.profiles enable row level security;
alter table public.farms enable row level security;
alter table public.crop_recommendations enable row level security;
alter table public.disease_scans enable row level security;
alter table public.fertilizer_recommendations enable row level security;
alter table public.irrigation_recommendations enable row level security;
alter table public.recommendation_results enable row level security;
alter table public.activity_logs enable row level security;
alter table public.model_metadata enable row level security;

-- ------------------------------------------------------------
-- PROFILES: users can read/update only their own profile.
-- Admins can read all profiles.
-- ------------------------------------------------------------
create policy "Users can view own profile"
    on public.profiles for select
    using (auth.uid() = id);

create policy "Admins can view all profiles"
    on public.profiles for select
    using (exists (
        select 1 from public.profiles p
        where p.id = auth.uid() and p.role = 'admin'
    ));

create policy "Users can update own profile"
    on public.profiles for update
    using (auth.uid() = id);


-- ------------------------------------------------------------
-- FARMS: users manage only farms they own. Admins see all.
-- ------------------------------------------------------------
create policy "Owners can view own farms"
    on public.farms for select
    using (auth.uid() = owner_id);

create policy "Admins can view all farms"
    on public.farms for select
    using (exists (
        select 1 from public.profiles p
        where p.id = auth.uid() and p.role = 'admin'
    ));

create policy "Owners can insert own farms"
    on public.farms for insert
    with check (auth.uid() = owner_id);

create policy "Owners can update own farms"
    on public.farms for update
    using (auth.uid() = owner_id);

create policy "Owners can delete own farms"
    on public.farms for delete
    using (auth.uid() = owner_id);


-- ------------------------------------------------------------
-- CROP_RECOMMENDATIONS / DISEASE_SCANS / FERTILIZER_RECOMMENDATIONS
-- / IRRIGATION_RECOMMENDATIONS: scoped via the parent farm's owner_id.
-- Why the subquery pattern: these tables don't store owner_id directly
-- (normalization) — ownership is derived through farm_id -> farms.owner_id.
-- ------------------------------------------------------------

create policy "Owners can view own crop recommendations"
    on public.crop_recommendations for select
    using (farm_id in (select id from public.farms where owner_id = auth.uid()));

create policy "Owners can insert own crop recommendations"
    on public.crop_recommendations for insert
    with check (farm_id in (select id from public.farms where owner_id = auth.uid()));

create policy "Owners can view own disease scans"
    on public.disease_scans for select
    using (farm_id in (select id from public.farms where owner_id = auth.uid()));

create policy "Owners can insert own disease scans"
    on public.disease_scans for insert
    with check (farm_id in (select id from public.farms where owner_id = auth.uid()));

create policy "Owners can view own fertilizer recommendations"
    on public.fertilizer_recommendations for select
    using (farm_id in (select id from public.farms where owner_id = auth.uid()));

create policy "Owners can insert own fertilizer recommendations"
    on public.fertilizer_recommendations for insert
    with check (farm_id in (select id from public.farms where owner_id = auth.uid()));

create policy "Owners can view own irrigation recommendations"
    on public.irrigation_recommendations for select
    using (farm_id in (select id from public.farms where owner_id = auth.uid()));

create policy "Owners can insert own irrigation recommendations"
    on public.irrigation_recommendations for insert
    with check (farm_id in (select id from public.farms where owner_id = auth.uid()));

-- Admins: read-all policies for analytics/admin panel
create policy "Admins can view all crop recommendations"
    on public.crop_recommendations for select
    using (exists (select 1 from public.profiles p where p.id = auth.uid() and p.role = 'admin'));

create policy "Admins can view all disease scans"
    on public.disease_scans for select
    using (exists (select 1 from public.profiles p where p.id = auth.uid() and p.role = 'admin'));


-- ------------------------------------------------------------
-- RECOMMENDATION_RESULTS: owned directly by user_id.
-- ------------------------------------------------------------
create policy "Users can view own recommendation results"
    on public.recommendation_results for select
    using (auth.uid() = user_id);

create policy "Users can insert own recommendation results"
    on public.recommendation_results for insert
    with check (auth.uid() = user_id);

create policy "Admins can view all recommendation results"
    on public.recommendation_results for select
    using (exists (select 1 from public.profiles p where p.id = auth.uid() and p.role = 'admin'));


-- ------------------------------------------------------------
-- ACTIVITY_LOGS: users see their own; only admins see all.
-- ------------------------------------------------------------
create policy "Users can view own activity logs"
    on public.activity_logs for select
    using (auth.uid() = user_id);

create policy "Admins can view all activity logs"
    on public.activity_logs for select
    using (exists (select 1 from public.profiles p where p.id = auth.uid() and p.role = 'admin'));


-- ------------------------------------------------------------
-- MODEL_METADATA: readable by all authenticated users (transparency
-- for explainability — users can see which model version served
-- their prediction). Only admins can insert/update (via training pipeline).
-- ------------------------------------------------------------
create policy "Authenticated users can view model metadata"
    on public.model_metadata for select
    using (auth.role() = 'authenticated');

create policy "Admins can manage model metadata"
    on public.model_metadata for insert
    with check (exists (select 1 from public.profiles p where p.id = auth.uid() and p.role = 'admin'));

create policy "Admins can update model metadata"
    on public.model_metadata for update
    using (exists (select 1 from public.profiles p where p.id = auth.uid() and p.role = 'admin'));