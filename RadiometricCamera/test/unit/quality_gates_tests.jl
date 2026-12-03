# The package's tooling gates (package-cleanup Phase 6; RC 0.11.0): the calling conventions (argorder_check, Core's vendored copy,
# with no allow-list), Aqua's checks one at a time, ExplicitImports (no implicit import, no stale
# explicit one), the JET ratchet (the report count of the package alone may only fall) and the stack's no-duplication check.

@testitem "quality: calling conventions (argorder_check)" begin
    using Test, RadiometricCamera
    import VisualGeometryToolkitCore
    include(joinpath(pkgdir(VisualGeometryToolkitCore), "test", "argorder_check.jl"))
    # no allow-list (the owner allows no exemptions): every finding fails
    @test !isfile(joinpath(pkgdir(RadiometricCamera), ".argorder_allow"))
    bad = check(RadiometricCamera)
    @test isempty(bad)
    isempty(bad) || foreach(f -> @warn("argument-order finding", f), bad)
    # the radiance draws take their type first (a type argument leads); the old order is a MethodError
    s = RadiometricCamera.RadianceSampler(8)
    @test_throws MethodError RadiometricCamera.draws(s, Float32, UInt64(7), 1)
    @test RadiometricCamera.draws(Float32, s, UInt64(7), 1) isa NTuple{2, Float32}
    @test RadiometricCamera.draws(s, UInt64(7), 1) === RadiometricCamera.draws(Float64, s, UInt64(7), 1)
end

@testitem "quality: Aqua" begin
    using Test, RadiometricCamera, Aqua
    Aqua.test_unbound_args(RadiometricCamera)
    Aqua.test_undefined_exports(RadiometricCamera)
    Aqua.test_project_extras(RadiometricCamera)
    Aqua.test_deps_compat(RadiometricCamera)
    Aqua.test_piracies(RadiometricCamera)
    Aqua.test_persistent_tasks(RadiometricCamera)
    Aqua.test_undocumented_names(RadiometricCamera)
    # every [deps] package is loaded by the package (RC 0.6.1: CUDA, read only by the extension, is a [weakdeps] trigger, and
    # `rc_backend` loads it by its package identity from the caller's environment)
    Aqua.test_stale_deps(RadiometricCamera)
    # not gated (recorded at the RC 0.11.0 baseline): test_ambiguities (2 between RC's methods and the stack's)
end

@testitem "quality: no duplication (check_duplication)" begin
    # Zero duplication, enforced as in every stack package: VisualGeometryToolkitCore's check over the package (name ownership against
    # the upstream stack, body similarity, whole files, retired patterns, backend branches, CPU/GPU twins) and the repository's files,
    # no exceptions: the repository has no DUPLICATION.toml (its last TEMPORARY entries went with Core 0.13.4's device policy)
    using Test, RadiometricCamera
    import VisualGeometryToolkitCore as VgtkCore
    found = VgtkCore.check_duplication(RadiometricCamera)
    isempty(found) || foreach(v -> println(stderr, v), found)
    @test isempty(found)
end

@testitem "quality: ExplicitImports" begin
    using Test, RadiometricCamera, ExplicitImports
    @test check_no_implicit_imports(RadiometricCamera) === nothing
    @test check_no_stale_explicit_imports(RadiometricCamera) === nothing
end

@testitem "quality: JET ratchet" begin
    using Test, RadiometricCamera, JET
    # the count of JET's reports on the package alone, at its RC 0.11.0 baseline: it may only fall — a new report fails here. 36: the
    # T0 count 34 plus the new public entry points start_geometry (two methods) and _start_state re-reporting the existing leaf sites
    # (load_session, load_state, board_features) that prepare_refinement reached (RC 0.11.0 ledger) — no new leaf. 35 (RC #8): the
    # grid GCV's `_gcv_selection` on a stated weight (now refused before the linearization) and the session's `settings_line` on a
    # `nothing` its own test excluded (read once, narrowed) are gone
    BASELINE = 35
    n = length(JET.get_reports(JET.report_package(RadiometricCamera; target_modules = (RadiometricCamera,), toplevel_logger = nothing)))
    @test n <= BASELINE
    n < BASELINE && @info "JET: $n reports, below the baseline $BASELINE — lower BASELINE to $n"
end
