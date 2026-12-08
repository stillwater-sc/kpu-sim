# A run directory whose trace.l0 is not an L0 file: kpu-run refuses it (exit 2) before the run, and leaves it as it was.
# -DDIR=<run dir> -DCMD=<kpu-run> -DPROGRAM=<program.csp> -DDECK=<deployment deck>
file(REMOVE_RECURSE ${DIR})
file(MAKE_DIRECTORY ${DIR})
file(WRITE ${DIR}/trace.l0 "someone's notes\n")
execute_process(COMMAND ${CMD} --program ${PROGRAM} --deploy ${DECK} --run-dir ${DIR}
                RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
file(READ ${DIR}/trace.l0 kept)
if(NOT code EQUAL 2 OR NOT err MATCHES "trace.l0 is not an L0 file" OR NOT kept STREQUAL "someone's notes\n"
   OR EXISTS ${DIR}/run.json)
    message(FATAL_ERROR "expected a refusal (exit 2) that leaves trace.l0 alone; got exit ${code}\n${out}\n${err}")
endif()
