include_guard(GLOBAL)

# The Crypto++ files the runtime's disc reader and ES signatures need, with the ABI macros every consumer shares.
set(MKW_CRYPTOPP_INTERFACE_DEFINITIONS CRYPTOPP_DISABLE_ASM CRYPTOPP_NO_GLOBAL_BYTE)
set(MKW_CRYPTOPP_SOURCES
    algparam.cpp allocate.cpp asn.cpp basecode.cpp cpu.cpp cryptlib.cpp dll.cpp
    ec2n.cpp ecp.cpp filters.cpp fips140.cpp gf2n.cpp gfpcrypt.cpp hex.cpp
    hmac.cpp hrtimer.cpp integer.cpp iterhash.cpp misc.cpp modes.cpp mqueue.cpp
    nbtheory.cpp oaep.cpp osrng.cpp primetab.cpp pubkey.cpp queue.cpp randpool.cpp
    rdtables.cpp rijndael.cpp rng.cpp sha.cpp)
list(TRANSFORM MKW_CRYPTOPP_SOURCES PREPEND "${CMAKE_CURRENT_LIST_DIR}/../third_party/cryptopp/")
