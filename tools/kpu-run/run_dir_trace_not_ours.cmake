# The run directory's trace.tileops (#837) is the run's own, and kpu-run never writes a partial one.
#   1. A trace.tileops that is not a tile-op trace: refused (exit 2) before the run, and left as it was.
#   2. A trace.tileops that is a FIFO: refused at once, not opened (an open would wait for a writer).
#   3. A trace.tileops.tmp that is a link: refused before the run, its target untouched and the earlier trace.tileops whole; a
#      stale regular temporary is the run's, removed and written fresh.
#   4. An earlier run's trace.tileops: the run's own, replaced. One under KPUL0, the magic before #837, is no longer a
#      trace (v0.12.0): refused like case 1.
#   5. A trace.l0, the name a run gave its trace before #837: no longer a name the run writes or removes, left alone.
# -DDIR=<run dir> -DCMD=<kpu-run> -DPROGRAM=<program.csp> -DDECK=<deployment deck>
macro(run_kpu)
    execute_process(COMMAND ${CMD} --program ${PROGRAM} --deploy ${DECK} --run-dir ${DIR}
                    RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 120)
endmacro()

# 1. someone's notes
file(REMOVE_RECURSE ${DIR})
file(MAKE_DIRECTORY ${DIR})
file(WRITE ${DIR}/trace.tileops "someone's notes\n")
run_kpu()
file(READ ${DIR}/trace.tileops kept)
if(NOT code EQUAL 2 OR NOT err MATCHES "trace.tileops is not a tile-op trace" OR NOT kept STREQUAL "someone's notes\n"
   OR EXISTS ${DIR}/run.json)
    message(FATAL_ERROR "1: expected a refusal (exit 2) that leaves trace.tileops alone; got exit ${code}\n${out}\n${err}")
endif()

# 2. a FIFO
# POSIX only: on Windows, an MSYS mkfifo (Git's) makes nothing Windows sees as a FIFO (CI on #833).
find_program(MKFIFO mkfifo)
if(UNIX AND MKFIFO)
    file(REMOVE_RECURSE ${DIR})
    file(MAKE_DIRECTORY ${DIR})
    execute_process(COMMAND ${MKFIFO} ${DIR}/trace.tileops RESULT_VARIABLE made)
    if(made EQUAL 0)
        run_kpu()
        if(NOT code EQUAL 2 OR NOT err MATCHES "trace.tileops is not a tile-op trace")
            message(FATAL_ERROR "2: expected a FIFO refused at once (exit 2); got exit ${code}\n${out}\n${err}")
        endif()
    endif()
endif()

# 3. a trace.tileops.tmp that is a link: refused before the run, so nothing is written through it
if(UNIX)
    file(REMOVE_RECURSE ${DIR} ${DIR}.victim)
    run_kpu()
    if(NOT code EQUAL 0 OR NOT EXISTS ${DIR}/trace.tileops)
        message(FATAL_ERROR "3: the first run should write trace.tileops; got exit ${code}\n${out}\n${err}")
    endif()
    file(READ ${DIR}/trace.tileops before)
    file(WRITE ${DIR}.victim "someone's file\n")
    file(CREATE_LINK ${DIR}.victim ${DIR}/trace.tileops.tmp SYMBOLIC)
    run_kpu()
    file(READ ${DIR}/trace.tileops after)
    file(READ ${DIR}.victim victim)
    if(NOT code EQUAL 2 OR NOT err MATCHES "trace.tileops.tmp is not a regular file" OR NOT after STREQUAL before
       OR NOT victim STREQUAL "someone's file\n")
        message(FATAL_ERROR "3: expected a refusal (exit 2), the earlier trace.tileops whole, and the link's target untouched; got exit ${code}\n${out}\n${err}")
    endif()
    file(REMOVE ${DIR}/trace.tileops.tmp ${DIR}.victim)
    file(WRITE ${DIR}/trace.tileops.tmp "a stale temporary\n")   # a regular one is the run's: removed, then written fresh
    run_kpu()
    if(NOT code EQUAL 0 OR NOT EXISTS ${DIR}/trace.tileops OR EXISTS ${DIR}/trace.tileops.tmp)
        message(FATAL_ERROR "3: the next run should replace trace.tileops and leave no temporary; got exit ${code}\n${out}\n${err}")
    endif()
endif()

# 4. an earlier run's trace is the run's own: replaced, and written with KPUTILEOPS (longer than the five bytes the check
#    once read, #838).
file(REMOVE_RECURSE ${DIR})
file(MAKE_DIRECTORY ${DIR})
file(WRITE ${DIR}/trace.tileops "KPUTILEOPS 1.2.0\nMIN_CONSUMER 1.0.0\nEND\n")
run_kpu()
file(STRINGS ${DIR}/trace.tileops now LIMIT_COUNT 1)
if(NOT code EQUAL 0 OR NOT now MATCHES "^KPUTILEOPS [0-9]")
    message(FATAL_ERROR "4: an earlier trace should be replaced by a KPUTILEOPS one; got exit ${code}, '${now}'\n${out}\n${err}")
endif()
#    One under KPUL0, the magic before #837, is no longer a trace (v0.12.0): refused like any file that is not, untouched.
file(WRITE ${DIR}/trace.tileops "KPUL0 1.2.0\nMIN_CONSUMER 1.0.0\nEND\n")
run_kpu()
file(READ ${DIR}/trace.tileops kept)
if(NOT code EQUAL 2 OR NOT kept STREQUAL "KPUL0 1.2.0\nMIN_CONSUMER 1.0.0\nEND\n")
    message(FATAL_ERROR "4: a KPUL0 trace.tileops should be refused and left alone; got exit ${code}\n${out}\n${err}")
endif()

# 5. trace.l0, the name before #837, trace or not: no longer a name the run writes or removes, so it is left alone.
foreach(content "KPUL0 1.2.0\nMIN_CONSUMER 1.0.0\nEND\n" "someone's notes\n")
    file(REMOVE_RECURSE ${DIR})
    file(MAKE_DIRECTORY ${DIR})
    file(WRITE ${DIR}/trace.l0 "${content}")
    run_kpu()
    file(READ ${DIR}/trace.l0 kept)
    if(NOT code EQUAL 0 OR NOT kept STREQUAL "${content}" OR NOT EXISTS ${DIR}/trace.tileops)
        message(FATAL_ERROR "5: a trace.l0 should be left alone, and trace.tileops written; got exit ${code}\n${out}\n${err}")
    endif()
endforeach()
