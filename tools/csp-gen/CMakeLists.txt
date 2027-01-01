# ============================================================================
# tools/csp-gen/CMakeLists.txt
# kpu-csp-gen -- write CSP programs (docs/plans/kpu-run-csp-programs.md step 1). The simulator,
# kpu-run, executes them; producing them is this tool's job.
# ============================================================================

kpu_add_tool(csp-gen
    FOLDER "Driver"
    DESCRIPTION "Write an operator's canonical schedule as a CSP program"
    SOURCES
        csp_gen.cpp
)

if(KPU_BUILD_TESTS)
    set(_expect ${CMAKE_SOURCE_DIR}/tools/kpu-run/expect_exit.cmake)
    set(_deploy ${CMAKE_SOURCE_DIR}/tests/program/deploy)

    # A program is written as csp 2, the one program format, with no --distributed (the one-format migration's
    # M5-3b-2): the default.
    add_test(NAME csp_gen_matmul
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=csp.2.*program.matmul.machine.mesh.1x1.*tensor.A.64,64..int8
            -P ${_expect}
    )
    # A gemm of any M, N and K (#384's edge-tile shapes): --m, --n and --k, with no --size. K's tile stays --tile's 4,
    # with a partial last call of 2, though 4 does not divide K (#953's default tries --tile as is first).
    add_test(NAME csp_gen_matmul_mnk
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--m$<SEMICOLON>7$<SEMICOLON>--n$<SEMICOLON>9$<SEMICOLON>--k$<SEMICOLON>6$<SEMICOLON>--tile$<SEMICOLON>4$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=tensor.A.7,6..int8.tile.4x4.*tensor.B.6,9..int8.tile.4x4.*tensor.C.7,9..int32
            -DMUST_NOT_MATCH=K.s.tile.is
            -P ${_expect}
    )
    # Each defaults to --size: only K given.
    add_test(NAME csp_gen_matmul_k_defaults_to_size
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>8$<SEMICOLON>--k$<SEMICOLON>12$<SEMICOLON>--tile$<SEMICOLON>4$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=0
            -DMUST_MATCH=tensor.A.8,12..int8.*tensor.B.12,8..int8.*tensor.C.8,8..int32
            -P ${_expect}
    )
    # Without --size, all three are needed; and they are a gemm's.
    add_test(NAME csp_gen_mnk_needs_size_or_all_three
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--m$<SEMICOLON>7$<SEMICOLON>--n$<SEMICOLON>9$<SEMICOLON>--tile$<SEMICOLON>4$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--size.is.required
            -P ${_expect}
    )
    add_test(NAME csp_gen_mnk_is_a_gemms
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>add$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--m$<SEMICOLON>16$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--m.does.not.apply.to.--distributed.--algo.add
            -P ${_expect}
    )
    add_test(NAME csp_gen_mnk_rejects_zero
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>8$<SEMICOLON>--n$<SEMICOLON>0$<SEMICOLON>--tile$<SEMICOLON>4$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--n:.a.positive.integer
            -P ${_expect}
    )
    # What only the flat format had, refused by name: LU's generation (v0.11.0; its csp 2 programs are checked in),
    # --l3 (csp 2's L3 is the deck's), weight-stationary (#395), and the unfused epilogue.
    add_test(NAME csp_gen_refuses_lu
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>lu$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json
            -DEXPECT_CODE=2
            -DMUST_MATCH=--algo.lu:.the.flat.format.retired.*v0.11.0.*tests/program/csp2/lu_
            -P ${_expect}
    )
    add_test(NAME csp_gen_refuses_l3
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>256$<SEMICOLON>--tile$<SEMICOLON>32$<SEMICOLON>--l3$<SEMICOLON>128
            -DEXPECT_CODE=2
            -DMUST_MATCH=--l3.sized.a.flat.program.s.L3.*--target
            -P ${_expect}
    )
    add_test(NAME csp_gen_refuses_weight_stationary
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>linear$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--dataflow$<SEMICOLON>ws
            -DEXPECT_CODE=2
            -DMUST_MATCH=--dataflow.ws:.weight-.and.input-stationary.are.not.in.csp.2.yet..#395
            -P ${_expect}
    )
    add_test(NAME csp_gen_refuses_unfused
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>linear$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--place$<SEMICOLON>unfused
            -DEXPECT_CODE=2
            -DMUST_MATCH=--place.unfused:.the.unfused.epilogue.retired
            -P ${_expect}
    )
    add_test(NAME csp_gen_rejects_bad_option
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--act$<SEMICOLON>relu
            -DEXPECT_CODE=2
            -DMUST_MATCH=--act.does.not.apply.to.--distributed.--algo.matmul
            -P ${_expect}
    )
    # An option followed by another option has no value: refused, nothing written.
    add_test(NAME csp_gen_rejects_missing_value
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--l3$<SEMICOLON>64$<SEMICOLON>-o$<SEMICOLON>--help
            -DEXPECT_CODE=2
            -DMUST_MATCH=-o:.missing.value
            -P ${_expect}
    )
    set_tests_properties(csp_gen_matmul csp_gen_matmul_mnk csp_gen_matmul_k_defaults_to_size
        csp_gen_mnk_needs_size_or_all_three csp_gen_mnk_is_a_gemms csp_gen_mnk_rejects_zero csp_gen_refuses_lu csp_gen_refuses_l3
        csp_gen_refuses_weight_stationary csp_gen_refuses_unfused csp_gen_rejects_bad_option csp_gen_rejects_missing_value
        PROPERTIES LABELS "program;csp;gen;v0.9")
    # A matmul bound to a mesh (#608): the P1 schedule, as dcsp text.
    add_test(NAME csp_gen_distributed_matmul
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.matmul.machine.mesh.2x2.*tensor.A.32,32..int8.*tensor.C.32,32..int32.*channel.a0to1.:.bm.E.0.
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_needs_a_mesh
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_t4.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=1
            -DMUST_MATCH=not.a.mesh
            -P ${_expect}
    )
    # P5 (#609): a broadcast, to every node of the mesh.
    add_test(NAME csp_gen_distributed_broadcast
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>broadcast$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.broadcast.machine.mesh.2x2.*vector.b.32..int32.*channel.fx3.:.bm.x.3.
            -P ${_expect}
    )
    # P6 (#610): Z = X + Y, both operands aligned.
    add_test(NAME csp_gen_distributed_add
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>add$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.add.machine.mesh.2x2.*call.add.l2.0.:0,.l2.0.:2..to.Z.0,0.
            -P ${_expect}
    )
    # P3 (#611): the row sums, chained west and broadcast back.
    add_test(NAME csp_gen_distributed_rowsum
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>rowsum$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.rowsum.machine.mesh.2x2.*vector.s.32..int32.*channel.p1to0.:.bm.W.1.
            -P ${_expect}
    )
    # P2 (#612): a 3 x 3 box filter, a halo exchange with four neighbours.
    add_test(NAME csp_gen_distributed_box3x3
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>box3x3$<SEMICOLON>--size$<SEMICOLON>16$<SEMICOLON>--tile$<SEMICOLON>8$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.box3x3.machine.mesh.2x2.*call.box3h_e.*call.box3v_s
            -P ${_expect}
    )
    # box3x3's tile is the mesh's: another --tile is refused, not ignored (#643's review).
    add_test(NAME csp_gen_distributed_box3x3_tile
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>box3x3$<SEMICOLON>--size$<SEMICOLON>16$<SEMICOLON>--tile$<SEMICOLON>4$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=1
            -DMUST_MATCH=one.tile.per.node:.on.this.2x2.mesh.a.16.x.16.X.is.in.8.x.8.tiles,.and.--tile.is.4
            -P ${_expect}
    )
    # P7 (#613): Y = X^T, every tile routed through the diagonal.
    add_test(NAME csp_gen_distributed_transpose
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>transpose$<SEMICOLON>--size$<SEMICOLON>16$<SEMICOLON>--tile$<SEMICOLON>8$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.transpose.machine.mesh.2x2.*tensor.Y.16,16..int32.tile.8x8.*call.transpose
            -P ${_expect}
    )
    # P8 (#614): E = (A . B) . D, T fused.
    add_test(NAME csp_gen_distributed_chained
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>chained$<SEMICOLON>--size$<SEMICOLON>16$<SEMICOLON>--tile$<SEMICOLON>8$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.chained_gemm.machine.mesh.2x2.*tensor.T.16,16..fp32.tile.8x8.temp
            -P ${_expect}
    )
    # P9 (#615): a KV-cache decode, append and windowed re-read.
    add_test(NAME csp_gen_distributed_append
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>append$<SEMICOLON>--size$<SEMICOLON>16$<SEMICOLON>--tile$<SEMICOLON>8$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.append.machine.mesh.2x2.*tensor.K.32,32..fp32.tile.8x8.inout
            -P ${_expect}
    )
    # P4 (#616): gather and scatter, the indices at the DMA.
    add_test(NAME csp_gen_distributed_gather
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>gather$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>8$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.gather.machine.mesh.2x2.*load.G.0,0..gather.E.by.idx.*store.Z.0,0..scatter.W.by.jdx
            -P ${_expect}
    )
    # The native gemm's epilogue (one format, M5-2a): a linear's bias, activation and block format on the drain, and
    # a matmul requantized per channel on the Combiner; an option of another operator is refused.
    add_test(NAME csp_gen_distributed_linear
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>linear$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed$<SEMICOLON>--act$<SEMICOLON>gelu$<SEMICOLON>--place$<SEMICOLON>bm.egress$<SEMICOLON>--format$<SEMICOLON>mxint8
            -DEXPECT_CODE=0
            -DMUST_MATCH=program.linear.machine.mesh.2x2.*tensor.C.32,32..fp32.*vector.b.32..fp32.*drain.C.0,0..*then.add.l2.0.:3.,.gelu,.mxint8
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_requant_channels
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--requant$<SEMICOLON>3,4$<SEMICOLON>--requant-channels
            -DEXPECT_CODE=0
            -DMUST_MATCH=tensor.C.32,32..int8.acc.int32.*vector.qm.32..int32.*vector.qs.32..int32.*call.gemm.*then.scale.l2.0.:
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_refuses_requant_range
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--requant$<SEMICOLON>2147483648,4
            -DEXPECT_CODE=2
            -DMUST_MATCH=shift.in.0[.][.]62
            -P ${_expect}
    )
    # A node's block in sub-blocks (M5-2b): 1 x 4 with A's panel staged (its four k tiles in L2 slots 0..3, B's four after them), and a
    # sub-block that does not divide the block, refused.
    add_test(NAME csp_gen_distributed_subblocks
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--sub$<SEMICOLON>1x4$<SEMICOLON>--stage-a
            -DEXPECT_CODE=0
            -DMUST_MATCH=channel.fa0.:.bm.a.0..->.l2.0..slots.0,.1,.2,.3[.;].*channel.fb0.:.bm.b.0..->.l2.0..slots.4,.5,.6,.7[.;].*channel.cc0.:.cf.0..->.l2.0..slots.8,.9,.10,.11[.;]
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_refuses_subblock
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--sub$<SEMICOLON>3x1
            -DEXPECT_CODE=1
            -DMUST_MATCH=does.not.divide.a.node.s.4x4.block
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_refuses_huge_subblock
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--sub$<SEMICOLON>4294967297x1
            -DEXPECT_CODE=2
            -DMUST_MATCH=--sub.'4294967297x1'
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_refuses_signed_subblock
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>64$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--sub$<SEMICOLON>1x-18446744073709551615
            -DEXPECT_CODE=2
            -DMUST_MATCH=--sub.'1x-18446744073709551615'
            -P ${_expect}
    )
    # Two rounds of a sub-block's L2 slots (M5-2d): A's, B's and the accumulator's, two each.
    add_test(NAME csp_gen_distributed_l2_buffers
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--sub$<SEMICOLON>1x1$<SEMICOLON>--l2-buffers$<SEMICOLON>2
            -DEXPECT_CODE=0
            -DMUST_MATCH=channel.fa0.:.bm.a.0..->.l2.0..slots.0,.1[.;].*channel.fb0.:.bm.b.0..->.l2.0..slots.2,.3[.;].*channel.cc0.:.cf.0..->.l2.0..slots.4,.5[.;]
            -P ${_expect}
    )
    # Three rounds: round k mod 3, A's, B's and the accumulator's slots three each.
    add_test(NAME csp_gen_distributed_l2_buffers_3
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--sub$<SEMICOLON>1x1$<SEMICOLON>--l2-buffers$<SEMICOLON>3
            -DEXPECT_CODE=0
            -DMUST_MATCH=channel.fa0.:.bm.a.0..->.l2.0..slots.0,.1,.2[.;].*channel.fb0.:.bm.b.0..->.l2.0..slots.3,.4,.5[.;].*channel.cc0.:.cf.0..->.l2.0..slots.6,.7,.8[.;]
            -P ${_expect}
    )
    # Six rounds of 1 + 1 + 1 slots need 18, and the L2 has 16: the generator refuses, naming both.
    add_test(NAME csp_gen_distributed_refuses_l2_buffers_over_l2
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--sub$<SEMICOLON>1x1$<SEMICOLON>--l2-buffers$<SEMICOLON>6
            -DEXPECT_CODE=1
            -DMUST_MATCH=18.L2.slots.*it.has.16
            -P ${_expect}
    )
    # Not a count of rounds: zero, a sign, past 64, or not a number.
    foreach(_bad 0 -1 65 x 1.5)
        string(MAKE_C_IDENTIFIER "${_bad}" _badn)
        add_test(NAME csp_gen_distributed_refuses_l2_buffers_${_badn}
            COMMAND ${CMAKE_COMMAND}
                -DCMD=$<TARGET_FILE:csp-gen>
                -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--sub$<SEMICOLON>1x1$<SEMICOLON>--l2-buffers$<SEMICOLON>${_bad}
                -DEXPECT_CODE=2
                -DMUST_MATCH=kpu-csp-gen:.--l2-buffers(:.missing.value|.is.1.)
                -P ${_expect}
        )
        set_tests_properties(csp_gen_distributed_refuses_l2_buffers_${_badn} PROPERTIES LABELS "program;csp;distributed;gen")
    endforeach()
    # Schedule to the drain (#953): the result path writes one L2 row an array clock, so without --tile-k, K's tile is
    # the smallest that lets each 64 x 64 int32 result tile (256 L2 rows) drain before the next ones fill the FIFOs.
    add_test(NAME csp_gen_distributed_k_tile_to_drain
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>256$<SEMICOLON>--tile$<SEMICOLON>64$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=tensor.A.256,256..int8.tile.64x256.*K.s.tile.is.256,.not.--tile.s.64:.with.a.shorter.one,.the.results.outrun
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_k_tile_stays
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>128$<SEMICOLON>--tile$<SEMICOLON>64$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=0
            -DMUST_MATCH=tensor.A.128,128..int8.tile.64x64.in
            -DMUST_NOT_MATCH=K.s.tile.is
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_refuses_no_drain
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>128$<SEMICOLON>--tile$<SEMICOLON>64$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1.json$<SEMICOLON>--distributed
            -DEXPECT_CODE=1
            -DMUST_MATCH=cannot.be.received.at.L-CA.*no.K.tile.of.64.to.128.gives.each.result.tile.the.time.to.drain
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_tile_k_kept
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>256$<SEMICOLON>--tile$<SEMICOLON>64$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed$<SEMICOLON>--tile-k$<SEMICOLON>64
            -DEXPECT_CODE=1
            -DMUST_MATCH=cannot.be.received.at.L-CA.*K.=.64
            -DMUST_NOT_MATCH=no.K.tile|K.s.tile.is
            -P ${_expect}
    )
    # A program L-CA does not plan (a requantized int32 accumulator) is written, with a note that its results were
    # not checked against L-CA's receiver: receiver_refusal's empty answer is not a pass for it (CodeRabbit on #1022).
    add_test(NAME csp_gen_distributed_unchecked_receiver
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_1x1_s1.json$<SEMICOLON>--distributed$<SEMICOLON>--requant$<SEMICOLON>3,4
            -DEXPECT_CODE=0
            -DMUST_MATCH=tensor.C.32,32..int8.*not.checked.against.L-CA.s.receiver:.L-CA.does.not.run.this.program
            -DMUST_NOT_MATCH=K.s.tile.is
            -P ${_expect}
    )
    add_test(NAME csp_gen_distributed_refuses_act_on_matmul
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--algo$<SEMICOLON>matmul$<SEMICOLON>--size$<SEMICOLON>32$<SEMICOLON>--tile$<SEMICOLON>16$<SEMICOLON>--target$<SEMICOLON>${_deploy}/kpu_dmm_2x2.json$<SEMICOLON>--distributed$<SEMICOLON>--act$<SEMICOLON>relu
            -DEXPECT_CODE=2
            -DMUST_MATCH=--act.does.not.apply.to.--distributed.--algo.matmul
            -P ${_expect}
    )
    # The help says what --distributed's dtype default is (#638's review).
    add_test(NAME csp_gen_distributed_dtype_documented
        COMMAND ${CMAKE_COMMAND}
            -DCMD=$<TARGET_FILE:csp-gen>
            -DARGS=--help
            -DEXPECT_CODE=0
            -DMUST_MATCH=default:.matmul.int8,.the.KPU.s.own.case.*linear.fp32.unless.--requant
            -P ${_expect}
    )
    set_tests_properties(csp_gen_distributed_matmul csp_gen_distributed_needs_a_mesh csp_gen_distributed_dtype_documented
        csp_gen_distributed_broadcast csp_gen_distributed_add csp_gen_distributed_rowsum csp_gen_distributed_box3x3
        csp_gen_distributed_box3x3_tile csp_gen_distributed_transpose
        csp_gen_distributed_chained csp_gen_distributed_append csp_gen_distributed_gather
        csp_gen_distributed_linear csp_gen_distributed_requant_channels csp_gen_distributed_refuses_act_on_matmul
        csp_gen_distributed_refuses_requant_range csp_gen_distributed_subblocks csp_gen_distributed_refuses_subblock csp_gen_distributed_refuses_huge_subblock
        csp_gen_distributed_refuses_signed_subblock csp_gen_distributed_l2_buffers csp_gen_distributed_l2_buffers_3
        csp_gen_distributed_refuses_l2_buffers_over_l2 csp_gen_distributed_k_tile_to_drain
        csp_gen_distributed_k_tile_stays csp_gen_distributed_refuses_no_drain csp_gen_distributed_tile_k_kept
        csp_gen_distributed_unchecked_receiver
        PROPERTIES LABELS "program;csp;distributed;gen")
endif()
