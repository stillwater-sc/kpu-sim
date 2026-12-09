# The run directory's trace.l0 is the run's own, and kpu-run never writes a partial one.
#   1. A trace.l0 that is not an L0 file: refused (exit 2) before the run, and left as it was.
#   2. A trace.l0 that is a FIFO: refused at once, not opened (an open would wait for a writer).
#   3. A trace.l0.tmp that is a link: refused before the run, its target untouched and the earlier trace.l0 whole; a
#      stale regular temporary is the run's, removed and written fresh.
#   4. An earlier run's trace.l0, under KPUL0 or KPUTILEOPS (#837): the run's own, replaced.
# -DDIR=<run dir> -DCMD=<kpu-run> -DPROGRAM=<program.csp> -DDECK=<deployment deck>
macro(run_kpu)
    execute_process(COMMAND ${CMD} --program ${PROGRAM} --deploy ${DECK} --run-dir ${DIR}
                    RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 120)
endmacro()

# 1. someone's notes
file(REMOVE_RECURSE ${DIR})
file(MAKE_DIRECTORY ${DIR})
file(WRITE ${DIR}/trace.l0 "someone's notes\n")
run_kpu()
file(READ ${DIR}/trace.l0 kept)
if(NOT code EQUAL 2 OR NOT err MATCHES "trace.l0 is not an L0 file" OR NOT kept STREQUAL "someone's notes\n"
   OR EXISTS ${DIR}/run.json)
    message(FATAL_ERROR "1: expected a refusal (exit 2) that leaves trace.l0 alone; got exit ${code}\n${out}\n${err}")
endif()

# 2. a FIFO
# POSIX only: on Windows, an MSYS mkfifo (Git's) makes nothing Windows sees as a FIFO (CI on #833).
find_program(MKFIFO mkfifo)
if(UNIX AND MKFIFO)
    file(REMOVE_RECURSE ${DIR})
    file(MAKE_DIRECTORY ${DIR})
    execute_process(COMMAND ${MKFIFO} ${DIR}/trace.l0 RESULT_VARIABLE made)
    if(made EQUAL 0)
        run_kpu()
        if(NOT code EQUAL 2 OR NOT err MATCHES "trace.l0 is not an L0 file")
            message(FATAL_ERROR "2: expected a FIFO refused at once (exit 2); got exit ${code}\n${out}\n${err}")
        endif()
    endif()
endif()

# 3. a trace.l0.tmp that is a link: refused before the run, so nothing is written through it
if(UNIX)
    file(REMOVE_RECURSE ${DIR} ${DIR}.victim)
    run_kpu()
    if(NOT code EQUAL 0 OR NOT EXISTS ${DIR}/trace.l0)
        message(FATAL_ERROR "3: the first run should write trace.l0; got exit ${code}\n${out}\n${err}")
    endif()
    file(READ ${DIR}/trace.l0 before)
    file(WRITE ${DIR}.victim "someone's file\n")
    file(CREATE_LINK ${DIR}.victim ${DIR}/trace.l0.tmp SYMBOLIC)
    run_kpu()
    file(READ ${DIR}/trace.l0 after)
    file(READ ${DIR}.victim victim)
    if(NOT code EQUAL 2 OR NOT err MATCHES "trace.l0.tmp is not a regular file" OR NOT after STREQUAL before
       OR NOT victim STREQUAL "someone's file\n")
        message(FATAL_ERROR "3: expected a refusal (exit 2), the earlier trace.l0 whole, and the link's target untouched; got exit ${code}\n${out}\n${err}")
    endif()
    file(REMOVE ${DIR}/trace.l0.tmp ${DIR}.victim)
    file(WRITE ${DIR}/trace.l0.tmp "a stale temporary\n")   # a regular one is the run's: removed, then written fresh
    run_kpu()
    if(NOT code EQUAL 0 OR NOT EXISTS ${DIR}/trace.l0 OR EXISTS ${DIR}/trace.l0.tmp)
        message(FATAL_ERROR "3: the next run should replace trace.l0 and leave no temporary; got exit ${code}\n${out}\n${err}")
    endif()
endif()

# 4. an earlier run's trace, under either magic, is the run's own: replaced, and written with KPUTILEOPS (#837). A run
#    before the rename wrote KPUL0, and one since writes KPUTILEOPS, which is longer than the five bytes the check read.
foreach(magic KPUL0 KPUTILEOPS)
    file(REMOVE_RECURSE ${DIR})
    file(MAKE_DIRECTORY ${DIR})
    file(WRITE ${DIR}/trace.l0 "${magic} 1.2.0\nMIN_CONSUMER 1.0.0\nEND\n")
    run_kpu()
    file(STRINGS ${DIR}/trace.l0 now LIMIT_COUNT 1)
    if(NOT code EQUAL 0 OR NOT now MATCHES "^KPUTILEOPS [0-9]")
        message(FATAL_ERROR "4: an earlier ${magic} trace should be replaced by a KPUTILEOPS one; got exit ${code}, '${now}'\n${out}\n${err}")
    endif()
endforeach()
