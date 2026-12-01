# A camera's spectral sensitivity (VisualRadiometryToolkitCore's fifth part of a `RadiometricCameraModel`) is not estimated by the
# calibration: every rebuild of the camera from an estimate keeps it (`_with_estimated_parts`), and a record, which holds the broadband one
# (VisualRadiometryToolkitIO's body), refuses a camera with another rather than dropping it.

@testitem "spectral sensitivity: a camera's part the calibration does not estimate survives its rebuilds" setup = [RCFixtures] begin
    using RadiometricCamera: _build_problem, _build_problem_grid, _extract_variables, _extract_variables_grid, _image_start, compute_mask,
                             Focus, FocusSpline, load_state, Material, RenderSettings, save_radiometric_camera, save_state,
                             TargetRadiometry, TargetState, TexturedTarget, HEIGHT_NC
    using StaticArrays
    using VisualGeometryToolkitCore: exp_so3
    using VisualRadiometryToolkitCore: AbstractSpectralSensitivity, BroadbandSensitivity, TensorProductVignetting, with_spectral_sensitivity

    struct TaggedSensitivity <: AbstractSpectralSensitivity end          # a sensitivity other than the default, this test's own

    tex = fixture_board()
    board = RadiometricCamera.with_facing(TexturedTarget([-1.0, -1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], tex), [0.0, 0.0, 1.5])
    W = H = 24
    lens = cam(VgtkCore.Lens(VgtkCore.DoubleSphere(0.25, 0.4)), 30.912, (12.24, 11.52), W, H)
    focus = Focus(FocusSpline(VgtkCore.grid_nodes(3, VgtkCore.Rect(0, 0, W, H))), [1 / (1.5 + 0.1 * sin(3i)) for i in 1:9])
    vig = RC.gauge_center_value(TensorProductVignetting((4, 4), VgtkCore.Rect(0, 0, W, H); degree = 2))
    poses = [VgtkCore.EuclideanMap(SMatrix{3, 3}(exp_so3(SVector(π, 0.0, 0.0)) * exp_so3(SVector(0.15 * cos(k), 0.12 * sin(k), 0.1 * k))),
                                   SVector(0.3 * cos(k), 0.3 * sin(k), 1.4 + 0.1 * k); check = false) for k in 1:2]
    a = zeros(3, 9); a[:, 1] .= (2.0, 1.9, 1.8)
    light = EnvironmentLight(SphericalHarmonicMap(a, 2), VgtkCore.centroid(board), 2.5)
    mat = Material(; roughness_ink = 0.12, roughness_paper = 0.35, refractive_index_ink = 1.65, refractive_index_paper = 1.33, diffuse_weight = 0.4)
    st = RenderSettings(; n_𝐩 = 2, n_ρ = 2, n_φ = 6, N = 4)
    function problem_of(camera)
        masks = [compute_mask(camera, p, board, st; δ = 0.02, backend = RadiometricCamera.KernelAbstractions.CPU()) for p in poses]
        return calibration_problem(board, st, camera, copy(poses), mat, light, [zeros(H, W, 3) for _ in 1:2]; masks)
    end
    tagged(camera) = with_spectral_sensitivity(camera, TaggedSensitivity())

    # the per-view LM's decoded camera (a parametric lens): the bundle's decode and the per-iteration callback's
    s = problem_of(tagged(RadiometricCameraModel(lens, focus, 0.0386, vig)))
    @test s.u0.camera.spectral_sensitivity === TaggedSensitivity()
    prob, idx = _build_problem(s.f, s.u0)
    c = first(_extract_variables(s.f, s.u0, prob.variables, idx))
    @test c.spectral_sensitivity === TaggedSensitivity() && c.focus == focus && c.aperture_radius == 0.0386

    # the per-tile LM's decoded camera (a grid lens)
    glens = _image_start(lens, (10, 10)).camera
    sg = problem_of(tagged(RadiometricCameraModel(glens, focus, 0.0386, vig)))
    probg, idxg = _build_problem_grid(sg.f, sg.u0; patch = (5, 5))
    cg = first(_extract_variables_grid(sg.f, sg.u0, probg.variables, idxg))
    @test cg.spectral_sensitivity === TaggedSensitivity() && cg.focus == focus

    mktempdir() do dir
        # a loaded state continues the run's camera: its four parts the state's, the run's spectral sensitivity kept
        rad = TargetRadiometry(mat, TargetState(; edge = [0.021, 0.034]))
        target = RadiometricTarget(nothing, zero(SVector{HEIGHT_NC, Float64}), nothing, rad)
        names = ["V01.png", "V02.png"]
        dec = RC.ObservationModel(RC.NoSensorRecord(), RC.Decoded(false), :RGB)
        state = (; camera = RadiometricCameraModel(lens, focus, 0.0312, vig), target, poses, names, light, settings = st, observation = dec, page_flip = nothing)
        save_state(joinpath(dir, "state.json"), state)
        sst = load_state(joinpath(dir, "state.json"))
        @test sst.camera.spectral_sensitivity === BroadbandSensitivity()          # the record's
        sr = problem_of(tagged(RadiometricCameraModel(lens, focus, 0.0386, vig)))
        RC.load_state_into!(sr.f, sr.u0, sst, names)
        @test sr.u0.camera.spectral_sensitivity === TaggedSensitivity() && sr.u0.camera.aperture_radius ≈ 0.0312

        # a record holds the broadband one (VisualRadiometryToolkitIO writes no other): a camera with another is refused by name, never written without it
        @test_throws "TaggedSensitivity" save_state(joinpath(dir, "tagged.json"), merge(state, (; camera = tagged(state.camera))))
        @test_throws "TaggedSensitivity" save_radiometric_camera(joinpath(dir, "camera.json"), RC.CalibratedCamera(tagged(state.camera), dec, st))
        @test !isfile(joinpath(dir, "tagged.json")) && !isfile(joinpath(dir, "camera.json"))
    end
end
