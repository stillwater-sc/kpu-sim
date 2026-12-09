# make_foreign_bundle.cmake: a run directory DIR whose bundle path DIR/BUNDLE holds a file that is not a record
# (notes.txt), for the tests that a run refuses it and keeps it. Run with -DDIR=<dir> -DBUNDLE=<name> -P.
if(NOT DIR OR NOT BUNDLE)
    message(FATAL_ERROR "make_foreign_bundle.cmake: give -DDIR and -DBUNDLE")
endif()
file(REMOVE_RECURSE "${DIR}")
file(MAKE_DIRECTORY "${DIR}/${BUNDLE}")
file(WRITE "${DIR}/${BUNDLE}/notes.txt" "not a record\n")
