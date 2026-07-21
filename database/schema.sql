-- ============================================================
-- Smart Agriculture Advisor — Database Schema
-- Target: Supabase PostgreSQL
-- ============================================================

create extension if not exists "uuid-ossp";

-- ============================================================
-- PROFILES
-- Extends Supabase's auth.users with app-specific fields.
-- Why: auth.users is managed entirely by Supabase Auth (passwords,
-- email verification). We never modify it directly — any app-level
-- field (role, display name) lives here, keyed on the same UUID.
-- ============================================================
create table public.profiles (
    id uuid primary key references auth.users(id) on delete cascade,
    email text not null unique,
    full_name text,
    role text not null default 'farmer' check (role in ('farmer', 'admin')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- Trigger: auto-create a profile row whenever a new auth user signs up.
-- Why a trigger, not an API call from the frontend: guarantees the
-- profile row exists atomically with the auth user — no race condition
-- where a user is authenticated but has no profile yet.
create function public.handle_new_user()
returns trigger as $$
begin
    insert into public.profiles (id, email, full_name)
    values (new.id, new.email, new.raw_user_meta_data->>'full_name');
    return new;
end;
$$ language plpgsql security definer;

create trigger on_auth_user_created
    after insert on auth.users
    for each row execute procedure public.handle_new_user();


-- ============================================================
-- FARMS
-- A profile can own multiple farms. All AI predictions are scoped
-- to a farm, not directly to a user — this matches real-world usage
-- (a farmer managing several plots with different soil/crop profiles).
-- ============================================================
create table public.farms (
    id uuid primary key default uuid_generate_v4(),
    owner_id uuid not null references public.profiles(id) on delete cascade,
    name text not null,
    location text,
    latitude double precision,
    longitude double precision,
    size_hectares double precision,
    soil_type text,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index idx_farms_owner_id on public.farms(owner_id);


-- ============================================================
-- MODEL_METADATA
-- Tracks every trained model version and its offline evaluation
-- metrics. Powers the dashboard's model comparison view AND is
-- referenced by every prediction row (traceability: which exact
-- model produced this recommendation?).
-- ============================================================
create table public.model_metadata (
    id uuid primary key default uuid_generate_v4(),
    module text not null check (module in
        ('crop_recommendation', 'disease_detection', 'fertilizer_recommendation')),
    model_name text not null,          -- e.g. 'xgboost', 'random_forest', 'mobilenetv2'
    version text not null,             -- e.g. 'v1'
    accuracy double precision,
    precision_score double precision,
    recall_score double precision,
    f1_score double precision,
    roc_auc double precision,
    training_time_seconds double precision,
    prediction_time_ms double precision,
    metrics jsonb,                     -- full metrics blob (confusion matrix, per-class scores)
    is_active boolean not null default false,  -- which model version is currently serving
    trained_at timestamptz not null default now(),
    created_at timestamptz not null default now(),

    unique (module, model_name, version)
);

create index idx_model_metadata_module_active on public.model_metadata(module, is_active);


-- ============================================================
-- CROP_RECOMMENDATIONS  (Module 1)
-- ============================================================
create table public.crop_recommendations (
    id uuid primary key default uuid_generate_v4(),
    farm_id uuid not null references public.farms(id) on delete cascade,
    model_id uuid references public.model_metadata(id),

    nitrogen double precision not null,
    phosphorus double precision not null,
    potassium double precision not null,
    temperature double precision not null,
    humidity double precision not null,
    ph double precision not null,
    rainfall double precision not null,

    predicted_crop text not null,
    confidence double precision not null check (confidence >= 0 and confidence <= 1),
    feature_importance jsonb,          -- SHAP / feature importance values for explainability

    created_at timestamptz not null default now()
);

create index idx_crop_rec_farm_id on public.crop_recommendations(farm_id);
create index idx_crop_rec_created_at on public.crop_recommendations(created_at desc);


-- ============================================================
-- DISEASE_SCANS  (Module 2)
-- ============================================================
create table public.disease_scans (
    id uuid primary key default uuid_generate_v4(),
    farm_id uuid not null references public.farms(id) on delete cascade,
    model_id uuid references public.model_metadata(id),

    image_url text not null,           -- Supabase Storage path
    predicted_disease text not null,
    confidence double precision not null check (confidence >= 0 and confidence <= 1),
    explanation jsonb,                 -- Grad-CAM regions / class probabilities

    created_at timestamptz not null default now()
);

create index idx_disease_scans_farm_id on public.disease_scans(farm_id);
create index idx_disease_scans_created_at on public.disease_scans(created_at desc);


-- ============================================================
-- FERTILIZER_RECOMMENDATIONS  (Module 3)
-- ============================================================
create table public.fertilizer_recommendations (
    id uuid primary key default uuid_generate_v4(),
    farm_id uuid not null references public.farms(id) on delete cascade,
    model_id uuid references public.model_metadata(id),

    crop text not null,
    nitrogen double precision,
    phosphorus double precision,
    potassium double precision,
    temperature double precision,
    humidity double precision,
    moisture double precision,

    predicted_fertilizer text not null,
    confidence double precision not null check (confidence >= 0 and confidence <= 1),

    created_at timestamptz not null default now()
);

create index idx_fertilizer_rec_farm_id on public.fertilizer_recommendations(farm_id);


-- ============================================================
-- IRRIGATION_RECOMMENDATIONS  (rule/heuristic-based, lighter module)
-- ============================================================
create table public.irrigation_recommendations (
    id uuid primary key default uuid_generate_v4(),
    farm_id uuid not null references public.farms(id) on delete cascade,

    soil_moisture double precision not null,
    temperature double precision,
    crop text,
    recommendation text not null,       -- e.g. "Irrigate 20mm within 24 hours"
    reasoning text not null,            -- rule-based explanation

    created_at timestamptz not null default now()
);

create index idx_irrigation_rec_farm_id on public.irrigation_recommendations(farm_id);


-- ============================================================
-- RECOMMENDATION_RESULTS  (Module 6 — Recommendation Engine output)
-- The combined, explainable final output referencing whichever
-- module predictions contributed to it, plus knowledge graph
-- context and expert rule flags.
-- ============================================================
create table public.recommendation_results (
    id uuid primary key default uuid_generate_v4(),
    user_id uuid not null references public.profiles(id) on delete cascade,
    farm_id uuid not null references public.farms(id) on delete cascade,

    crop_recommendation_id uuid references public.crop_recommendations(id),
    disease_scan_id uuid references public.disease_scans(id),
    fertilizer_recommendation_id uuid references public.fertilizer_recommendations(id),
    irrigation_recommendation_id uuid references public.irrigation_recommendations(id),

    knowledge_graph_context jsonb,      -- entities/relationships used in reasoning
    expert_rule_flags jsonb,            -- which rules fired (e.g. "brown_spot_warning")
    final_summary text not null,        -- human-readable combined explanation

    created_at timestamptz not null default now()
);

create index idx_recommendation_results_user_id on public.recommendation_results(user_id);
create index idx_recommendation_results_farm_id on public.recommendation_results(farm_id);
create index idx_recommendation_results_created_at on public.recommendation_results(created_at desc);


-- ============================================================
-- ACTIVITY_LOGS  (Admin panel / audit trail)
-- ============================================================
create table public.activity_logs (
    id uuid primary key default uuid_generate_v4(),
    user_id uuid references public.profiles(id) on delete set null,
    action text not null,               -- e.g. "crop_prediction_created", "login"
    metadata jsonb,
    created_at timestamptz not null default now()
);

create index idx_activity_logs_user_id on public.activity_logs(user_id);
create index idx_activity_logs_created_at on public.activity_logs(created_at desc);


-- ============================================================
-- updated_at auto-touch trigger (reused across tables)
-- ============================================================
create function public.touch_updated_at()
returns trigger as $$
begin
    new.updated_at = now();
    return new;
end;
$$ language plpgsql;

create trigger touch_profiles_updated_at
    before update on public.profiles
    for each row execute procedure public.touch_updated_at();

create trigger touch_farms_updated_at
    before update on public.farms
    for each row execute procedure public.touch_updated_at();