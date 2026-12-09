# The run directory's trace.l0 is the run's own, and kpu-run never writes a partial one.
#   1. A trace.l0 that is not an L0 file: refused (exit 2) before the run, and left as it was.
#   2. A trace.l0 that is a FIFO: refused at once, not opened (an open would wait for a writer).
#   3. A trace.l0.tmp whose write fails when it flushes (/dev/full): exit 2, and the earlier run's trace.l0 kept
#      whole; the next run, with the device free, replaces it.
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
find_program(MKFIFO mkfifo)
if(MKFIFO)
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

# 3. a write that fails when it flushes
if(UNIX AND EXISTS /dev/full)
    file(REMOVE_RECURSE ${DIR})
    run_kpu()
    if(NOT code EQUAL 0 OR NOT EXISTS ${DIR}/trace.l0)
        message(FATAL_ERROR "3: the first run should write trace.l0; got exit ${code}\n${out}\n${err}")
    endif()
    file(READ ${DIR}/trace.l0 before)
    file(CREATE_LINK /dev/full ${DIR}/trace.l0.tmp SYMBOLIC)
    run_kpu()
    file(READ ${DIR}/trace.l0 after)
    if(NOT code EQUAL 2 OR NOT err MATCHES "cannot write .*trace.l0" OR NOT after STREQUAL before
       OR IS_SYMLINK ${DIR}/trace.l0.tmp)
        message(FATAL_ERROR "3: expected exit 2, the earlier trace.l0 whole, and no trace.l0.tmp; got exit ${code}\n${out}\n${err}")
    endif()
    run_kpu()
    if(NOT code EQUAL 0 OR NOT EXISTS ${DIR}/trace.l0 OR EXISTS ${DIR}/trace.l0.tmp)
        message(FATAL_ERROR "3: the next run should replace trace.l0; got exit ${code}\n${out}\n${err}")
    endif()
endif()
