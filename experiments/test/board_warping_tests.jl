# The supplement's board-warping figure (scripts/board_warping.jl, configs/supplement/board_warping.toml, src/board_warping.jl; the
# drawing code src/paper_figures/board_warping.jl): the config of record loads, names its six cases and keys its product by their
# refinements; and the figures stage's work on the calibrated targets of the refinements the paper's figure was drawn from
# (fixtures/paper_figures/board-warping/: six records of 3 kB) writes the figure folder's table of these cases and the paper's
# files. No item starts the driver: its --plan is the drivers item's (drivers_tests.jl, DRIVERS). No real run: the refinements need
# the GPU and the published data.
@testitem "board warping: the config of record, its cases and its product" default_imports = false begin
    using Test
    using DrWatson
    using TOML: TOML
    include(srcdir("experiments.jl"))
    include(srcdir("drivers.jl"))
    include(srcdir("radiometric_refinement.jl"))
    include(srcdir("paper_figures", "PaperFigures.jl"))
    include(srcdir("board_warping.jl"))

    path = projectdir("configs", "supplement", "board_warping.toml")
    cfg = load_board_warping_config(path)
    rc = board_warping_refinements(cfg)
    cases = board_warping_cases(cfg)
    # the config of record with an edit, as a file of its own
    edited(f) = (c = TOML.parsefile(path); f(c); p = joinpath(mktempdir(), "board_warping.toml"); open(io -> TOML.print(io, c), p, "w"); p)

    @testset "the cases: one per set, in the figure's order, each a case of the refinements' config" begin
        @test [c.set for c in cases] == ["ag30", "ag10fe", "ag08ta", "si30", "si30fe", "si17ta"]            # the figure's rows, one after the other
        @test [c.case for c in cases] == ["$(c.set)_spline_warped" for c in cases] && all(c -> c.model == "spline", cases)
        @test first(cases) == (; case = "ag30_spline_warped", set = "ag30", model = "spline")
        @test all(c -> haskey(rc["cases"], c.case), cases)
        @test Dict(c.set => c.case for c in cases) == cfg["sets"]                                             # nothing but [sets] is read
    end

    @testset "the camera model of the cases, by their names" begin
        @test board_warping_model(cfg["sets"]) == "spline"
        @test board_warping_model(Dict("a" => "a_kb_warped", "b_2" => "b_2_kb_warped")) == "kb"
        @test_throws ArgumentError board_warping_model(Dict("a" => "a_kb_warped", "b" => "b_spline_warped"))   # two camera models
        @test_throws ArgumentError board_warping_model(Dict("a" => "b_kb_warped"))                            # not the set's name
        @test_throws ArgumentError board_warping_model(Dict("a" => "a_kb"))                                   # not a ..._warped case
        @test_throws ArgumentError board_warping_model(Dict("a" => "a_warped"))                               # no camera model
    end

    @testset "the figure of record: the paper's name, layout, bands, mesh and view" begin
        f = cfg["figure"]; L = board_warping_layout(f)
        @test L.rows == [("AprilGrid", ("ag30", "ag10fe", "ag08ta")), ("Siemens stars", ("si30", "si30fe", "si17ta"))]
        @test L.columns == ("Sigma 14\\,mm lens", "Fisheye lens", "Tamron 20\\,mm lens")
        @test f["asset_dir"] == "board-warping" && haskey(PaperFigures.FIGURES, "board-warping")              # the paper's file names; the drawing code the stage runs
        @test f["band_heights_mm"] == [0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0] && f["max_bands"] == 8
        @test f["mesh_stride"] == 10 && f["view_azimuth_elevation_deg"] == [20, 38] && f["height_exaggeration"] == 50
        @test sort(collect(keys(f))) == ["asset_dir", "band_heights_mm", "columns", "drawing", "height_exaggeration", "max_bands", "mesh_stride", "rows",
                                         "view_azimuth_elevation_deg"] && cfg["heights"]["samples"] == 201
        @test f["drawing"] == "board-warping"                                                                 # the drawing code of sets of any sessions
    end

    @testset "a key that is not the config's or is not there, a case that does not exist, a layout or a setting that does not fit: refused" begin
        @test load_board_warping_config(edited(identity))["figure"] == cfg["figure"]                               # the copy itself loads
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["heights"]["sample"] = 201))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["heights"]["samples"] = 1))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["colour"] = "red"))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["model"] = "spline"))      # the cases are named, no model is chosen
        @test_throws ArgumentError load_board_warping_config(edited(c -> delete!(c["figure"], "columns")))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["colours"] = Dict("scale" => "RdBu")))
        @test_throws ArgumentError load_board_warping_config(edited(c -> delete!(c["figure"], "mesh_stride")))     # a setting of the drawing: the code has no value for it
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["asset_dir"] = ""))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["band_heights_mm"] = [0.5, 0.25]))   # not ascending
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["band_heights_mm"] = Float64[]))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["max_bands"] = 0))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["mesh_stride"] = 2.5))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["view_azimuth_elevation_deg"] = [20, 120]))   # the panels' height holds for 0 … 90° alone
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["view_azimuth_elevation_deg"] = [20]))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["figure"]["height_exaggeration"] = 0))
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["sets"]["si30fe"] = "si30fe_bc5_warped"))   # no such case in the refinements' config
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["sets"]["si30"] = "si30_kb_warped"))       # a case, of another camera model than the rest
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["sets"]["si30"] = "ag30_spline_warped"))   # another set's case
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["sets"]["si30"] = ["si30_spline_warped", "si30_kb_warped"]))   # one case per set
        @test_throws ArgumentError load_board_warping_config(edited(c -> pop!(c["figure"]["rows"][1]["sets"])))    # a row with two sets, three columns
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["sets"]["sitla"] = "sitla_spline_warped"))   # a case, but no row draws the set
        @test_throws ArgumentError load_board_warping_config(edited(c -> c["upstream"]["radiometric_refinement"] = "configs/experiments/none.toml"))
    end

    @testset "the product: the supplement's, keyed by its tables and every case's refinement, not by the thread count" begin
        p = board_warping_figures_product(cfg)
        @test p.experiment == "supplement/board_warping" && p.name == "figures" && p.output == "numbers.tex"
        @test p.record["upstream"] == Dict(c.case => refinement_product(rc, c.case).key for c in cases) && length(p.record["upstream"]) == 6
        @test !haskey(p.record, "execution")
        @test board_warping_figures_product(load_board_warping_config(edited(identity))).key == p.key          # the config's content, wherever its file lies
        other(f) = (c = deepcopy(cfg); f(c); board_warping_figures_product(c).key)
        @test other(c -> c["figure"]["columns"][1] = "Sigma 14\\,mm") != p.key && other(c -> c["heights"]["samples"] = 101) != p.key
        @test other(c -> c["figure"]["height_exaggeration"] = 25) != p.key && other(c -> c["figure"]["asset_dir"] = "board-warping-check") != p.key
    end
end

@testitem "board warping: the stored refinements' heights, their table and the paper's figure" default_imports = false begin
    using Test
    using DrWatson
    using JSON: JSON
    include(srcdir("experiments.jl"))
    include(srcdir("drivers.jl"))
    include(srcdir("radiometric_refinement.jl"))
    include(srcdir("paper_figures", "PaperFigures.jl"))
    include(srcdir("board_warping.jl"))

    F = projectdir("test", "fixtures", "paper_figures", "board-warping"); E = joinpath(F, "expected")
    cfg = load_board_warping_config(projectdir("configs", "supplement", "board_warping.toml"))
    rows = [split(l, '\t') for l in readlines(joinpath(F, "cases.tsv"))[2:end] if !isempty(l)]
    cases = [(; case = String(r[1]), set = String(r[2]), model = String(r[3]), product = joinpath(F, r[4])) for r in rows]
    quietly(f) = redirect_stdout(f, devnull)
    # two text files with the same lines but the first, which names the generator
    same(a, b) = (la = readlines(a); lb = readlines(b); length(la) == length(lb) && la[2:end] == lb[2:end])
    files_under(dir) = sort([relpath(joinpath(r, f), dir) for (r, _, fs) in walkdir(dir) for f in fs])
    record(key) = joinpath(F, "products", key, "radiometric_target.json")

    # the stored cases are the config's, in its order: nothing else is stored, nothing else is read
    @test [(; c.case, c.set, c.model) for c in cases] == board_warping_cases(cfg)
    @test sort(readdir(joinpath(F, "products"))) == sort([basename(c.product) for c in cases])

    @testset "one height field: the page, the lattice, the nodes" begin
        x = board_warping_heights(record("cb974231c49f581c"); samples = 201)                                  # ag30_spline_warped
        @test (x.W, x.H) == (0.979, 0.979) && size(x.Z) == (201, 201) && length(x.nodes) == 25
        @test [(q.u, q.v) for q in x.nodes[1:6]] == [(0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.75, 0.0), (1.0, 0.0), (0.0, 0.25)]   # u runs first, v from the top
        @test all(q -> isapprox(q.surface, q.height; atol = 1e-12), x.nodes)                                  # the spline takes the stored heights at its nodes
        @test all(q -> isapprox(x.Z[round(Int, 200 * q.u) + 1, round(Int, 200 * q.v) + 1], q.surface; atol = 1e-12), x.nodes)   # Z[i, j] at (u_i, v_j)
        @test round(1e3 * x.Z[1, 1]; digits = 6) == -0.655228 && round(1e3 * x.Z[201, 1]; digits = 6) == -2.214855   # the top-left and the top-right corner [mm]
        @test isapprox(extrema(x.Z) .* 1e3 |> collect, [-2.2149, 0.3968]; atol = 5e-5)                        # the figure folder's meta.toml
        y = board_warping_heights(record("cb974231c49f581c"); samples = 41)                                   # a coarser lattice: the same surface
        @test size(y.Z) == (41, 41) && isapprox(y.Z, x.Z[1:5:end, 1:5:end]; atol = 1e-12)
        @test (z = board_warping_heights(record("0c9917f6d6087128"); samples = 5); (z.W, z.H) == (1.0, 1.0))  # si30_spline_warped: the Siemens page
    end

    @testset "a record that does not fit is refused" begin
        r = JSON.parsefile(record("cb974231c49f581c")); dir = mktempdir()
        edited(f) = (c = deepcopy(r); f(c); p = joinpath(dir, "radiometric_target_$(length(readdir(dir))).json"); open(io -> JSON.print(io, c), p, "w"); p)
        @test board_warping_heights(edited(identity); samples = 5).W == 0.979                                 # the copy itself reads
        @test_throws ArgumentError board_warping_heights(edited(c -> c["warping_aspect"] = 0.5); samples = 5)   # not the page's aspect
        @test_throws ArgumentError board_warping_heights(edited(c -> delete!(c, "target")); samples = 5)        # no page
        @test_throws ArgumentError write_board_warping_data(mktempdir(), [(; case = "c", set = "s", model = "m", product = mktempdir())]; samples = 5)   # no record
    end

    dir = mktempdir()
    quietly(() -> board_warping_figure(dir, cases, cfg))

    @testset "the data folder, as the drawing code reads it" begin
        @test readlines(joinpath(dir, "cases.tsv")) == ["case\tset\tmodel\trefine_product"; [join((c.case, c.set, c.model, c.product), '\t') for c in cases]]
        @test sort(readdir(joinpath(dir, "dump"))) == sort([["$(c.case).f64" for c in cases]; ["$(c.case)_nodes.tsv" for c in cases]])
        x = board_warping_heights(record("cb974231c49f581c"); samples = 201)
        W, H, z = PaperFigures.BoardWarping.bw_load(joinpath(dir, "dump"), "ag30_spline_warped")             # mm; rows = v, columns = u
        @test W ≈ 979 && H ≈ 979 && z == 1e3 .* permutedims(x.Z)
        @test filesize(joinpath(dir, "dump", "ag30_spline_warped.f64")) == 8 * (3 + 201^2)
        @test readlines(joinpath(dir, "dump", "ag30_spline_warped_nodes.tsv"))[1:3] ==
              ["u\tv\tnodal_height_mm\tsurface_mm", "0.000000\t0.000000\t-0.655228\t-0.655228", "0.250000\t0.000000\t-0.461394\t-0.461394"]
    end

    @testset "the table: the figure folder's numbers of these cases; one block per case and nothing else" begin
        @test same(joinpath(dir, "meta.toml"), joinpath(E, "meta.toml"))
        meta = readlines(joinpath(dir, "meta.toml"))
        @test [l for l in meta if startswith(l, "[")] == ["[cases.$(c.case)]" for c in cases]
        @test count(startswith("page_mm = "), meta) == 6 && count(startswith("surface_min_mm = "), meta) == 6 && count(startswith("surface_max_mm = "), meta) == 6
    end

    @testset "the figure: the paper's files; the caption and source.toml stay in the product" begin
        paper = filter(!=("meta.toml"), files_under(E))
        @test length(paper) == 8 && files_under(joinpath(dir, "assets")) == paper                            # the frame, six panels, the key: nothing else is published
        for f in paper
            @test same(joinpath(dir, "assets", f), joinpath(E, f))
        end
        @test isfile(joinpath(dir, "board-warping-caption.tex")) && isfile(joinpath(dir, "source.toml"))
        @test occursin("(spline camera model)", read(joinpath(dir, "board-warping-caption.tex"), String))
        @test occursin("in bands of 0.5\\,mm", read(joinpath(dir, "board-warping-caption.tex"), String))
    end

    @testset "another layout, mesh and name; a drawing the code does not have, a setting left out; a stage that names itself" begin
        fig = cfg["figure"]
        one = mktempdir()                                                                                     # one target's row, a coarser mesh
        quietly(() -> board_warping_drawing(dir, one, merge(fig, Dict("rows" => fig["rows"][2:2], "mesh_stride" => 20)); model = "spline"))
        @test files_under(joinpath(one, "board-warping")) == ["key.tex", "si17ta.tex", "si30.tex", "si30fe.tex"]
        frame = read(joinpath(one, "board-warping.tex"), String)
        @test occursin("1 rows (the targets) x 3 columns", frame) && occursin("Siemens stars", frame) && !occursin("AprilGrid", frame)
        panel = read(joinpath(one, "board-warping", "si30.tex"), String)
        @test occursin("refine product 0c9917f6d6087128", panel)                                              # si30_spline_warped
        @test occursin("11 x 11 mesh points", panel) && occursin("mesh/rows=11,", panel)                      # every 20th of 201 samples
        # another name: the files and the paths in them carry it, every line of a panel but the first is the paper's
        other = mktempdir()
        quietly(() -> board_warping_drawing(dir, other, merge(fig, Dict("asset_dir" => "warping-check")); model = "spline"))
        @test files_under(other) == sort(vcat(["source.toml", "warping-check-caption.tex", "warping-check.tex", "warping-check/key.tex"],
                                              ["warping-check/$(c.set).tex" for c in cases]))
        @test occursin("\\input{\\rcfigdir/warping-check/ag30}", read(joinpath(other, "warping-check.tex"), String))
        @test startswith(readline(joinpath(other, "warping-check", "ag30.tex")), "% warping-check/ag30.tex — generated by ")
        @test same(joinpath(other, "warping-check", "ag30.tex"), joinpath(E, "board-warping", "ag30.tex"))
        # the drawing code has no value of its own for what it draws: a setting left out is an error, and the tables take none
        generate(; options...) = quietly(() -> PaperFigures.generate("board-warping"; data = dir, out = mktempdir(), options...))
        @test_throws UndefKeywordError generate(; part = "figure3d", asset_dir = "board-warping", model = "spline", board_warping_layout(fig)...)
        @test_throws MethodError generate(; part = "tables", mesh_stride = 10)
        @test_throws ErrorException generate(; part = "figure")                                            # the drawing with image panels is not here
        # a stage that names itself: the first lines of the table and of the figure's files name it, every other line is the same
        named = mktempdir()
        quietly(() -> board_warping_tables(dir, named, fig; writer = "a driver (its stage)"))
        quietly(() -> board_warping_drawing(dir, named, fig; model = "spline", writer = "a driver (its stage)"))
        @test endswith(readline(joinpath(named, "meta.toml")), "written by a driver (its stage)") && same(joinpath(named, "meta.toml"), joinpath(E, "meta.toml"))
        @test endswith(readline(joinpath(named, "source.toml")), "written by a driver (its stage)")
        for f in ("board-warping.tex", "board-warping/key.tex", "board-warping/ag30.tex")
            @test readline(joinpath(named, f)) == "% $f — generated by a driver (its stage); do not edit." && same(joinpath(named, f), joinpath(E, f))
        end
        # the stage figures of the driver hands over its own name
        @test occursin("writer = \"experiments/\$DRIVER (stage figures; T. Harder's \$(replace(CFG[\"figure\"][\"drawing\"], \"-\" => \"_\")).py)\")",
                       read(scriptsdir("board_warping.jl"), String))                                          # board_warping.py for this config's drawing
    end
end


# The board warping across lenses (configs/supplement/board_warping_lenses.toml, the same driver): the paper's figure, drawn by
# src/paper_figures/board_warping_offsets.jl — per board the planar board plus the board's offsets learned with each lens as
# surfaces, and maps of the difference between the offsets learned with two lenses. The config of record loads with the session's
# six cases and that drawing's settings, and a setting that does not fit is refused; and the drawing and the tables from REDUCED
# height fields (fixtures/paper_figures/board-warping-lenses/: every 5th sample of each of the six fields, 13 kB each) are the
# stored files (expected/offsets, expected/offsets-tables: what the Python generator board_warping_offsets.py wrote from the same
# data, in one folder), every line but the first, which names the generator, and every pixel of the six maps.
@testitem "board warping across lenses: the config of record; the board's offsets as surfaces and maps from reduced height fields, as the Python generator wrote them" default_imports = false begin
    using Test
    using DrWatson
    using TOML: TOML
    using SHA: sha256
    include(srcdir("experiments.jl"))
    include(srcdir("drivers.jl"))
    include(srcdir("radiometric_refinement.jl"))
    include(srcdir("paper_figures", "PaperFigures.jl"))
    include(srcdir("board_warping.jl"))

    path = projectdir("configs", "supplement", "board_warping_lenses.toml")
    cfg = load_board_warping_config(path); fig = cfg["figure"]
    F = projectdir("test", "fixtures", "paper_figures", "board-warping-lenses"); data = joinpath(F, "data"); E = joinpath(F, "expected", "offsets")
    quietly(f) = redirect_stdout(f, devnull)
    # two text files with the same lines but the first, which names the generator
    same(a, b) = (la = readlines(a); lb = readlines(b); length(la) == length(lb) && la[2:end] == lb[2:end])
    files_under(dir) = sort([relpath(joinpath(r, f), dir) for (r, _, fs) in walkdir(dir) for f in fs])
    edited(f) = (c = TOML.parsefile(path); f(c); p = joinpath(mktempdir(), "board_warping_lenses.toml"); open(io -> TOML.print(io, c), p, "w"); p)
    refused(f) = try load_board_warping_config(edited(f)); false catch err; err isa ArgumentError end

    @testset "the config of record: the session's six cases, the drawing of the board's offsets, a product of its own" begin
        cases = board_warping_cases(cfg); rc = board_warping_refinements(cfg)
        @test [c.set for c in cases] == ["bw_ag_14mm", "bw_ag_tamron", "bw_ag_fisheye", "bw_si_14mm", "bw_si_tamron", "bw_si_fisheye"]   # the figure's rows, one after the other
        @test all(c -> c.case == "$(c.set)_spline_warped" && c.model == "spline", cases)
        @test sort(collect(keys(rc["cases"]))) == sort([c.case for c in cases])                              # the session's config holds these six cases alone
        @test fig["drawing"] == "board-warping-offsets" && fig["asset_dir"] == "board-warping-lenses" && haskey(PaperFigures.FIGURES, fig["drawing"])
        @test sort(collect(keys(fig))) == sort(collect((BOARD_WARPING_FIGURE_KEYS..., BOARD_WARPING_DRAWINGS["board-warping-offsets"]...)))
        @test board_warping_pairs(fig) == [((1, 2), ("Sigma 14\\,mm \$-\$", "Tamron 20\\,mm")), ((3, 2), ("Fisheye \$-\$", "Tamron 20\\,mm")), ((1, 3), ("Sigma 14\\,mm \$-\$", "Fisheye"))]
        @test fig["lenses"] == ["Sigma 14\\,mm", "Tamron 20\\,mm", "fisheye"] && fig["offset_enlargement"] == 50 && fig["view_azimuth_elevation_deg"] == [20, 25]
        @test fig["map_width_share"] == 0.4 && fig["map_band_heights_mm"] == [0.1, 0.2] && fig["map_max_bands"] == 8 && fig["map_pixels_per_sample"] == 3 &&
              fig["box_margin_rounding_mm"] == 0.5
        @test sort([String.(split(l, '\t')[1:3]) for l in readlines(joinpath(data, "cases.tsv"))[2:end]]) == sort([[c.case, c.set, c.model] for c in cases])   # the fixture's
        other = load_board_warping_config(projectdir("configs", "supplement", "board_warping.toml"))
        p = board_warping_figures_product(cfg)
        @test p.experiment == "supplement/board_warping" && p.key != board_warping_figures_product(other).key && length(p.record["upstream"]) == 6
    end

    @testset "a drawing that is not the driver's, a key of another drawing, a setting that does not fit: refused" begin
        @test load_board_warping_config(edited(identity))["figure"] == fig                                    # the copy itself loads
        @test refused(c -> delete!(c["figure"], "drawing"))                                                   # the drawing code is the config's to name
        @test refused(c -> c["figure"]["drawing"] = "vignetting")                                             # a generator, but none of this driver's
        @test refused(c -> c["figure"]["height_exaggeration"] = 50)                                           # the heights' drawings' key: this drawing enlarges the whole offset
        @test refused(c -> delete!(c["figure"], "pairs")) && refused(c -> delete!(c["figure"], "map_width_share"))
        @test refused(c -> pop!(c["figure"]["lenses"]))                                                       # one lens per column
        @test refused(c -> c["figure"]["pairs"][1]["columns"] = [1, 1]) && refused(c -> c["figure"]["pairs"][1]["columns"] = [1, 4])
        @test refused(c -> c["figure"]["pairs"][1]["header"] = ["Sigma 14\\,mm"]) && refused(c -> c["figure"]["pairs"][1]["label"] = "x")
        @test refused(c -> c["figure"]["offset_enlargement"] = 0) && refused(c -> c["figure"]["box_margin_rounding_mm"] = -0.5)
        @test refused(c -> c["figure"]["map_band_heights_mm"] = [0.2, 0.1]) && refused(c -> c["figure"]["map_max_bands"] = 0)
        @test refused(c -> c["figure"]["map_width_share"] = 1.5) && refused(c -> c["figure"]["map_pixels_per_sample"] = 2.5)
    end

    @testset "the figure: the surfaces, the maps and their pixels, the two keys, the frame, the caption" begin
        # cases.tsv names each refine product relative to the data folder (products/<key>): the drawing reads its radiometric_target.json
        out = mktempdir()
        cd(() -> quietly(() -> board_warping_drawing(data, out, fig; model = "spline")), data)
        maps = filter(endswith(".png"), files_under(out))
        @test length(maps) == 6 && sort(vcat(filter(!endswith(".png"), files_under(out)), "pixels.sha256")) == files_under(E)
        for f in filter(f -> !endswith(f, ".png") && f != "board-warping-lenses-caption.tex", files_under(out))
            @test same(joinpath(out, f), joinpath(E, f))
        end
        @test read(joinpath(out, "board-warping-lenses-caption.tex")) == read(joinpath(E, "board-warping-lenses-caption.tex"))   # one line
        # the maps' pixels (expected/pixels.sha256: 8-bit RGB, row by row, three bytes per pixel)
        stored = Dict(String(r[3]) => (String(r[1]), String(r[2])) for r in (split(l) for l in eachline(joinpath(E, "pixels.sha256")) if !isempty(strip(l)) && !startswith(l, "#")))
        @test sort(collect(keys(stored))) == maps
        for f in maps
            img = PaperFigures.load_png(joinpath(out, f))
            @test (bytes2hex(sha256(vec(permutedims(img, (3, 2, 1))))), "$(size(img, 2))x$(size(img, 1))") == stored[f]
        end
        frame = read(joinpath(out, "board-warping-lenses.tex"), String)
        @test occursin("surfaces: the planar board plus the board offsets learned with this lens", frame) &&
              occursin("maps: length of the difference between the board offsets learned with two lenses", frame)
    end

    @testset "the tables (meta.toml): the three-lens tables and, per board and pair, the difference between the board's offsets" begin
        out = mktempdir()
        cd(() -> quietly(() -> board_warping_tables(data, out, fig)), data)
        @test same(joinpath(out, "meta.toml"), joinpath(F, "expected", "offsets-tables", "meta.toml"))
        meta = TOML.parsefile(joinpath(out, "meta.toml"))
        @test sort(collect(keys(meta))) == ["boards", "cases", "offsets"] && sort(collect(keys(meta["offsets"]))) == ["aprilgrid", "siemens_stars"]
        @test sort(collect(keys(meta["offsets"]["aprilgrid"]["bw_ag_14mm - bw_ag_tamron"]))) == ["inplane_rms_mm", "max_mm", "normal_rms_mm", "rms_mm"]
        generate(; options...) = cd(() -> quietly(() -> PaperFigures.generate("board-warping-offsets"; data, out = mktempdir(), options...)), data)
        @test_throws UndefKeywordError generate(; part = "tables", rows = board_warping_layout(fig).rows)     # the pairs of lenses are the caller's to state
        @test_throws ErrorException generate(; part = "figure")                                               # the one drawing is `figure3d`
    end
end

# The session's HEIGHTS alone (the drawing src/paper_figures/board_warping_lenses.jl, which a config may name): the board-warping
# figure's panels under the session's caption and tables with the lenses' agreement per board, from the same reduced height fields,
# are what the Python generator (board_warping_lenses.py) wrote from them (expected/3d, expected/tables), every line but the first,
# which names the generator. No config of record names this drawing: its settings are stated here.
@testitem "board warping across lenses: the session's heights alone, the figure and the tables from reduced height fields, as the Python generator wrote them" default_imports = false begin
    using Test
    using DrWatson
    include(srcdir("experiments.jl"))
    include(srcdir("drivers.jl"))
    include(srcdir("radiometric_refinement.jl"))
    include(srcdir("paper_figures", "PaperFigures.jl"))
    include(srcdir("board_warping.jl"))

    # the board-warping figure's bands, mesh, view and exaggeration (configs/supplement/board_warping.toml), the session's sets
    fig = merge(load_board_warping_config(projectdir("configs", "supplement", "board_warping.toml"))["figure"],
                Dict{String, Any}("drawing" => "board-warping-lenses", "asset_dir" => "board-warping-lenses",
                                  "rows" => [Dict("label" => "AprilGrid", "sets" => ["bw_ag_14mm", "bw_ag_fisheye", "bw_ag_tamron"]),
                                             Dict("label" => "Siemens stars", "sets" => ["bw_si_14mm", "bw_si_fisheye", "bw_si_tamron"])]))
    F = projectdir("test", "fixtures", "paper_figures", "board-warping-lenses"); data = joinpath(F, "data"); E = joinpath(F, "expected")
    quietly(f) = redirect_stdout(f, devnull)
    # two text files with the same lines but the first, which names the generator
    same(a, b) = (la = readlines(a); lb = readlines(b); length(la) == length(lb) && la[2:end] == lb[2:end])
    files_under(dir) = sort([relpath(joinpath(r, f), dir) for (r, _, fs) in walkdir(dir) for f in fs])

    @testset "the figure, panels as 3-D surfaces" begin
        @test fig["columns"] == ["Sigma 14\\,mm lens", "Fisheye lens", "Tamron 20\\,mm lens"] && haskey(BOARD_WARPING_DRAWINGS, fig["drawing"])
        out = mktempdir()
        quietly(() -> board_warping_drawing(data, out, fig; model = "spline"))
        @test files_under(out) == files_under(joinpath(E, "3d")) && !any(endswith(".png"), files_under(out))  # a surface panel has no image file
        for f in filter(!=("board-warping-lenses-caption.tex"), files_under(out))
            @test same(joinpath(out, f), joinpath(E, "3d", f))
        end
        @test read(joinpath(out, "board-warping-lenses-caption.tex")) == read(joinpath(E, "3d", "board-warping-lenses-caption.tex"))   # one line: the session's caption
    end

    @testset "the tables (meta.toml)" begin
        # cases.tsv names each refine product relative to the data folder (products/<key>): the tables read its radiometric_target.json
        out = mktempdir()
        cd(() -> quietly(() -> board_warping_tables(data, out, fig)), data)
        @test same(joinpath(out, "meta.toml"), joinpath(E, "tables", "meta.toml"))
        @test PaperFigures.BoardWarpingLenses.bwl_inplane(joinpath(data, "products", "0d17e0c3a2fdbd97")) ==
              Dict("aspect" => 0.0004707669490990178, "skew" => -5.9860911534606815e-05)
    end

    @testset "one board's row alone; a part the code does not have, a setting left out" begin
        out = mktempdir()
        quietly(() -> board_warping_drawing(data, out, merge(fig, Dict("rows" => fig["rows"][1:1])); model = "spline"))
        @test files_under(joinpath(out, "board-warping-lenses")) == sort!([["bw_ag_$lens.tex" for lens in ("14mm", "fisheye", "tamron")]; "key.tex"])
        @test occursin("the AprilGrid target stayed in place", read(joinpath(out, "board-warping-lenses-caption.tex"), String))
        generate(; options...) = quietly(() -> PaperFigures.generate("board-warping-lenses"; data, out = mktempdir(), options...))
        @test_throws ErrorException generate(; part = "figure")                                               # the drawing with image panels is not here
        @test_throws ErrorException generate(; part = "difference")                                           # nor the figure of the lenses' differences
        @test_throws UndefKeywordError generate(; part = "tables")                                            # the boards and their sets are the caller's to state
    end
end
