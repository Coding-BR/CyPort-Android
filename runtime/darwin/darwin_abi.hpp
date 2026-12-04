#pragma once

#include <cstdint>
#include <string>

namespace cyport::darwin {

// Darwin errno values (<sys/errno.h>, ELAST = 106). 1..34 have the same numbers as Linux except 11:
// Darwin 11 is EDEADLK, Linux 11 is EAGAIN. Everything above 34 differs.
inline constexpr int kDarwinEPERM = 1;
inline constexpr int kDarwinENOENT = 2;
inline constexpr int kDarwinESRCH = 3;
inline constexpr int kDarwinEINTR = 4;
inline constexpr int kDarwinEIO = 5;
inline constexpr int kDarwinENXIO = 6;
inline constexpr int kDarwinE2BIG = 7;
inline constexpr int kDarwinENOEXEC = 8;
inline constexpr int kDarwinEBADF = 9;
inline constexpr int kDarwinECHILD = 10;
inline constexpr int kDarwinEDEADLK = 11;
inline constexpr int kDarwinENOMEM = 12;
inline constexpr int kDarwinEACCES = 13;
inline constexpr int kDarwinEFAULT = 14;
inline constexpr int kDarwinENOTBLK = 15;
inline constexpr int kDarwinEBUSY = 16;
inline constexpr int kDarwinEEXIST = 17;
inline constexpr int kDarwinEXDEV = 18;
inline constexpr int kDarwinENODEV = 19;
inline constexpr int kDarwinENOTDIR = 20;
inline constexpr int kDarwinEISDIR = 21;
inline constexpr int kDarwinEINVAL = 22;
inline constexpr int kDarwinENFILE = 23;
inline constexpr int kDarwinEMFILE = 24;
inline constexpr int kDarwinENOTTY = 25;
inline constexpr int kDarwinETXTBSY = 26;
inline constexpr int kDarwinEFBIG = 27;
inline constexpr int kDarwinENOSPC = 28;
inline constexpr int kDarwinESPIPE = 29;
inline constexpr int kDarwinEROFS = 30;
inline constexpr int kDarwinEMLINK = 31;
inline constexpr int kDarwinEPIPE = 32;
inline constexpr int kDarwinEDOM = 33;
inline constexpr int kDarwinERANGE = 34;
inline constexpr int kDarwinEAGAIN = 35;
inline constexpr int kDarwinEINPROGRESS = 36;
inline constexpr int kDarwinEALREADY = 37;
inline constexpr int kDarwinENOTSOCK = 38;
inline constexpr int kDarwinEDESTADDRREQ = 39;
inline constexpr int kDarwinEMSGSIZE = 40;
inline constexpr int kDarwinEPROTOTYPE = 41;
inline constexpr int kDarwinENOPROTOOPT = 42;
inline constexpr int kDarwinEPROTONOSUPPORT = 43;
inline constexpr int kDarwinESOCKTNOSUPPORT = 44;
inline constexpr int kDarwinENOTSUP = 45;
inline constexpr int kDarwinEPFNOSUPPORT = 46;
inline constexpr int kDarwinEAFNOSUPPORT = 47;
inline constexpr int kDarwinEADDRINUSE = 48;
inline constexpr int kDarwinEADDRNOTAVAIL = 49;
inline constexpr int kDarwinENETDOWN = 50;
inline constexpr int kDarwinENETUNREACH = 51;
inline constexpr int kDarwinENETRESET = 52;
inline constexpr int kDarwinECONNABORTED = 53;
inline constexpr int kDarwinECONNRESET = 54;
inline constexpr int kDarwinENOBUFS = 55;
inline constexpr int kDarwinEISCONN = 56;
inline constexpr int kDarwinENOTCONN = 57;
inline constexpr int kDarwinESHUTDOWN = 58;
inline constexpr int kDarwinETOOMANYREFS = 59;
inline constexpr int kDarwinETIMEDOUT = 60;
inline constexpr int kDarwinECONNREFUSED = 61;
inline constexpr int kDarwinELOOP = 62;
inline constexpr int kDarwinENAMETOOLONG = 63;
inline constexpr int kDarwinEHOSTDOWN = 64;
inline constexpr int kDarwinEHOSTUNREACH = 65;
inline constexpr int kDarwinENOTEMPTY = 66;
inline constexpr int kDarwinEPROCLIM = 67;
inline constexpr int kDarwinEUSERS = 68;
inline constexpr int kDarwinEDQUOT = 69;
inline constexpr int kDarwinESTALE = 70;
inline constexpr int kDarwinEREMOTE = 71;
inline constexpr int kDarwinEBADRPC = 72;
inline constexpr int kDarwinERPCMISMATCH = 73;
inline constexpr int kDarwinEPROGUNAVAIL = 74;
inline constexpr int kDarwinEPROGMISMATCH = 75;
inline constexpr int kDarwinEPROCUNAVAIL = 76;
inline constexpr int kDarwinENOLCK = 77;
inline constexpr int kDarwinENOSYS = 78;
inline constexpr int kDarwinEFTYPE = 79;
inline constexpr int kDarwinEAUTH = 80;
inline constexpr int kDarwinENEEDAUTH = 81;
inline constexpr int kDarwinEPWROFF = 82;
inline constexpr int kDarwinEDEVERR = 83;
inline constexpr int kDarwinEOVERFLOW = 84;
inline constexpr int kDarwinEBADEXEC = 85;
inline constexpr int kDarwinEBADARCH = 86;
inline constexpr int kDarwinESHLIBVERS = 87;
inline constexpr int kDarwinEBADMACHO = 88;
inline constexpr int kDarwinECANCELED = 89;
inline constexpr int kDarwinEIDRM = 90;
inline constexpr int kDarwinENOMSG = 91;
inline constexpr int kDarwinEILSEQ = 92;
inline constexpr int kDarwinENOATTR = 93;
inline constexpr int kDarwinEBADMSG = 94;
inline constexpr int kDarwinEMULTIHOP = 95;
inline constexpr int kDarwinENODATA = 96;
inline constexpr int kDarwinENOLINK = 97;
inline constexpr int kDarwinENOSR = 98;
inline constexpr int kDarwinENOSTR = 99;
inline constexpr int kDarwinEPROTO = 100;
inline constexpr int kDarwinETIME = 101;
inline constexpr int kDarwinEOPNOTSUPP = 102;
inline constexpr int kDarwinENOPOLICY = 103;
inline constexpr int kDarwinENOTRECOVERABLE = 104;
inline constexpr int kDarwinEOWNERDEAD = 105;
inline constexpr int kDarwinEQFULL = 106;
inline constexpr int kDarwinELAST = 106;

// Darwin open() flags
inline constexpr int kDarwinORdonly = 0x0000;
inline constexpr int kDarwinOWronly = 0x0001;
inline constexpr int kDarwinORdwr = 0x0002;
inline constexpr int kDarwinOAccmode = 0x0003;
inline constexpr int kDarwinONonblock = 0x0004;
inline constexpr int kDarwinOAppend = 0x0008;
inline constexpr int kDarwinOCreat = 0x0200;
inline constexpr int kDarwinOTrunc = 0x0400;
inline constexpr int kDarwinOExcl = 0x0800;
inline constexpr int kDarwinONofollow = 0x0100;
inline constexpr int kDarwinODirectory = 0x00100000;
inline constexpr int kDarwinOCloexec = 0x01000000;

// Darwin mmap() flags
inline constexpr int kDarwinMapShared = 0x0001;
inline constexpr int kDarwinMapPrivate = 0x0002;
inline constexpr int kDarwinMapFixed = 0x0010;
inline constexpr int kDarwinMapJit = 0x0800;
inline constexpr int kDarwinMapAnon = 0x1000;

struct DarwinTimespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};

// Darwin arm64 struct stat (64-bit inodes, 144 bytes)
struct DarwinStat {
    int32_t st_dev;
    uint16_t st_mode;
    uint16_t st_nlink;
    uint64_t st_ino;
    uint32_t st_uid;
    uint32_t st_gid;
    int32_t st_rdev;
    uint32_t _pad0;
    DarwinTimespec st_atimespec;
    DarwinTimespec st_mtimespec;
    DarwinTimespec st_ctimespec;
    DarwinTimespec st_birthtimespec;
    int64_t st_size;
    int64_t st_blocks;
    int32_t st_blksize;
    uint32_t st_flags;
    uint32_t st_gen;
    int32_t st_lspare;
    int64_t st_qspare[2];
};
static_assert(sizeof(DarwinStat) == 144, "DarwinStat size must be 144 bytes");

// Darwin arm64 struct dirent (64-bit inodes)
struct DarwinDirent {
    uint64_t d_ino;
    uint64_t d_seekoff;
    uint16_t d_reclen;
    uint16_t d_namlen;
    uint8_t d_type;
    char d_name[1024];
};

// Darwin struct statvfs (macOS arm64)
struct DarwinStatvfs {
    uint64_t f_bsize;
    uint64_t f_frsize;
    uint32_t f_blocks;
    uint32_t f_bfree;
    uint32_t f_bavail;
    uint32_t f_files;
    uint32_t f_ffree;
    uint32_t f_favail;
    uint64_t f_fsid;
    uint64_t f_flag;
    uint64_t f_namemax;
};

// Darwin mach_timebase_info
struct DarwinMachTimebaseInfo {
    uint32_t numer;
    uint32_t denom;
};

// Darwin pthread types
inline constexpr int64_t kDarwinMutexSigInit = 0x32AAABA7LL;
inline constexpr int64_t kDarwinCondSigInit = 0x3CB0B1BBLL;
inline constexpr int64_t kDarwinRwlockSigInit = 0x2DA8B3B4LL;
inline constexpr int64_t kDarwinOnceSigInit = 0x30B1BCBALL;

struct DarwinPthreadMutex {
    int64_t sig;
    char opaque[56];
};
static_assert(sizeof(DarwinPthreadMutex) == 64);

struct DarwinPthreadMutexAttr {
    int64_t sig;
    char opaque[8];
};

struct DarwinPthreadCond {
    int64_t sig;
    char opaque[40];
};
static_assert(sizeof(DarwinPthreadCond) == 48);

struct DarwinPthreadCondAttr {
    int64_t sig;
    char opaque[8];
};

struct DarwinPthreadRwlock {
    int64_t sig;
    char opaque[192];
};

struct DarwinPthreadAttr {
    int64_t sig;
    char opaque[56];
};

struct DarwinPthreadOnce {
    int64_t sig;
    char opaque[8];
};

int linux_errno_to_darwin(int linux_err);
int darwin_errno_to_linux(int darwin_err);
int* darwin_errno_ptr();
void sync_darwin_errno_from_host();

// Path remapping (macOS bundle / sandbox paths -> Android game/save paths)
void set_path_mappings(const std::string& app_bundle_dir, const std::string& user_data_dir);
std::string remap_darwin_path(const char* path);
// Serves host_path (a file the runtime wrote into its own data folder) for every game path that ends with suffix
// (ASCII case-insensitive), so a game file can be changed without touching the read-only game folder. Logged once per
// suffix when first served.
void set_game_file_override(const std::string& suffix, const std::string& host_path);
// Logs what <game_root>/archive holds as the host lists it: every folder with its exact letter case (archive/Mac and
// archive/mac can both exist where the storage tells case apart) and per archive folder the number of entries and
// .archive files, with the names of the .archive files. Evidence for runs where the game opens only some archives.
void log_game_archive_tree(const std::string& game_root);

}  // namespace cyport::darwin
