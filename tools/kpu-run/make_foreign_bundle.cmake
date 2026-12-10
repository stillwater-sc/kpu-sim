# make_foreign_bundle.cmake: a run directory DIR whose bundle path DIR/BUNDLE holds a file that is not a record
# (notes.txt), for the tests that a run refuses it and keeps it; with -DOWNED=1, an earlier run's own aflow bundle,
# for the tests that a run removes it. Run with -DDIR=<dir> -DBUNDLE=<name> [-DOWNED=1] -P.
if(NOT DIR OR NOT BUNDLE)
    message(FATAL_ERROR "make_foreign_bundle.cmake: give -DDIR and -DBUNDLE")
endif()
file(REMOVE_RECURSE "${DIR}")
file(MAKE_DIRECTORY "${DIR}/${BUNDLE}")
if(OWNED)   # an earlier run's own bundle instead: a kpu-aflow manifest
    file(WRITE "${DIR}/${BUNDLE}/manifest.json" "{\"format\": \"kpu-aflow\", \"version\": 1}\n")
else()
    file(WRITE "${DIR}/${BUNDLE}/notes.txt" "not a record\n")
endif()
