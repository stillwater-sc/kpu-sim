# Unpack the checked-in version-6 records (tests/fixtures/v6/records.tar.gz) into DEST, afresh: the version-6 readers'
# tests read them there (the fixture v6_records; the one-format migration's M3d-2b, decided 2026-12-06).
#   cmake -DARCHIVE=<records.tar.gz> -DDEST=<dir> -P extract_v6.cmake   (registered as v6_fixtures_extract by tests/CMakeLists.txt)
if(NOT ARCHIVE OR NOT DEST)
    message(FATAL_ERROR "extract_v6: ARCHIVE and DEST are required")
endif()
file(REMOVE_RECURSE "${DEST}")
file(MAKE_DIRECTORY "${DEST}")
file(ARCHIVE_EXTRACT INPUT "${ARCHIVE}" DESTINATION "${DEST}")
