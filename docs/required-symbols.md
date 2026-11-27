# Требуемые внешние символы Cyberpunk 2077 (macOS ARM64)

Всего импортируемых символов: **63523**

## Сводка по библиотекам

| Библиотека | Кол-во импортов |
| :--- | ---: |
| `<WEAK_LOOKUP>` | 62681 |
| `/usr/lib/libSystem.B.dylib` | 303 |
| `/usr/lib/libc++.1.dylib` | 203 |
| `/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation` | 44 |
| `/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation` | 43 |
| `/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit` | 36 |
| `/System/Library/Frameworks/Metal.framework/Versions/A/Metal` | 32 |
| `/usr/lib/libobjc.A.dylib` | 32 |
| `/System/Library/Frameworks/CoreGraphics.framework/Versions/A/CoreGraphics` | 32 |
| `@executable_path/../Frameworks/libBink2MacArm64.dylib` | 21 |
| `/usr/lib/libcurl.4.dylib` | 16 |
| `/System/Library/Frameworks/AudioToolbox.framework/Versions/A/AudioToolbox` | 15 |
| `/System/Library/Frameworks/IOKit.framework/Versions/A/IOKit` | 15 |
| `/System/Library/Frameworks/GameController.framework/Versions/A/GameController` | 11 |
| `@rpath/libREDGalaxy64.dylib` | 10 |
| `/System/Library/Frameworks/CoreHaptics.framework/Versions/A/CoreHaptics` | 8 |
| `/System/Library/Frameworks/AVFAudio.framework/Versions/A/AVFAudio` | 6 |
| `/System/Library/Frameworks/QuartzCore.framework/Versions/A/QuartzCore` | 6 |
| `/usr/lib/libbz2.1.0.dylib` | 3 |
| `/System/Library/Frameworks/CoreAudio.framework/Versions/A/CoreAudio` | 3 |
| `/System/Library/Frameworks/SystemConfiguration.framework/Versions/A/SystemConfiguration` | 2 |
| `/System/Library/Frameworks/MetricKit.framework/Versions/A/MetricKit` | 1 |

## Разбивка системных импортов по категориям (`runtime/darwin/` и `runtime/objc/`)

- **Other / C Runtime**: 63067
- **Threads & Sync**: 53
- **ObjC Runtime**: 31
- **Filesystem / POSIX IO**: 24
- **libdispatch (GCD)**: 12
- **Memory**: 9
- **Mach Kernel API**: 8
- **Sysctl / Process Env**: 5
- **Dynamic Linker (dyld)**: 4
- **Network / Events**: 3
- **Blocks Runtime**: 2
- **C++ ABI / Unwind**: 1

## Полный список внешних импортов по библиотекам

> Примечание: `<WEAK_LOOKUP>` (coalesced C++/RTTI символы внутри самого бинарника) вынесены в `work/inspect_report.json`, чтобы не перегружать отчёт.

### `/usr/lib/libSystem.B.dylib` (303)

- `__Block_object_assign`
- `__Block_object_dispose`
- `__DefaultRuneLocale`
- `__FE_DFL_ENV`
- `__NSConcreteGlobalBlock`
- `__NSConcreteStackBlock`
- `__NSGetExecutablePath`
- `__Unwind_Resume`
- `___assert_rtn`
- `___chkstk_darwin`
- `___cxa_atexit`
- `___error`
- `___exp10`
- `___exp10f`
- `___maskrune`
- `___memcpy_chk`
- `___memmove_chk`
- `___memset_chk`
- `___powidf2`
- `___sincos_stret`
- `___sincosf_stret`
- `___sprintf_chk`
- `___stack_chk_fail`
- `___stack_chk_guard`
- `___stderrp`
- `___stdinp`
- `___stdoutp`
- `___strcat_chk`
- `___strcpy_chk`
- `___strncpy_chk`
- `___tolower`
- `___toupper`
- `___udivti3`
- `__availability_version_check` *(weak)*
- `__dispatch_main_q`
- `__tlv_atexit`
- `__tlv_bootstrap`
- `_abort`
- `_access`
- `_acos`
- `_acosf`
- `_asin`
- `_asinf`
- `_atan`
- `_atan2`
- `_atan2f`
- `_atanf`
- `_atexit`
- `_atof`
- `_atoi`
- `_atol`
- `_bzero`
- `_calloc`
- `_cbrtf`
- `_chmod`
- `_clearerr`
- `_clock_gettime`
- `_close`
- `_closedir`
- `_cos`
- `_cosf`
- `_dirname`
- `_dispatch_async`
- `_dispatch_data_create`
- `_dispatch_get_global_queue`
- `_dispatch_once`
- `_dispatch_once_f` *(weak)*
- `_dispatch_queue_create`
- `_dispatch_release`
- `_dispatch_semaphore_create`
- `_dispatch_semaphore_signal`
- `_dispatch_semaphore_wait`
- `_dispatch_set_target_queue`
- `_div`
- `_dlclose`
- `_dlerror`
- `_dlopen`
- `_dlsym`
- `_exit`
- `_exp`
- `_exp2`
- `_exp2f`
- `_expf`
- `_fclose`
- `_fcntl`
- `_fegetenv`
- `_feof`
- `_ferror`
- `_fesetenv`
- `_fflush`
- `_fgetc`
- `_fgets`
- `_fmod`
- `_fmodf`
- `_fnmatch`
- `_fopen`
- `_fprintf`
- `_fputc`
- `_fputs`
- `_fputws`
- `_fread`
- `_free`
- `_freelocale`
- `_freopen`
- `_frexp`
- `_fseek`
- `_fseeko`
- `_fstat`
- `_fsync`
- `_ftell`
- `_ftello`
- `_ftruncate`
- `_fwrite`
- `_getc`
- `_getcwd`
- `_getenv`
- `_getlogin`
- `_getpid`
- `_getpwuid_r`
- `_gettimeofday`
- `_getuid`
- `_gmtime`
- `_gmtime_r`
- `_in6addr_any`
- `_kevent`
- `_kevent64`
- `_kqueue`
- `_ldexp`
- `_localeconv`
- `_localtime`
- `_localtime_r`
- `_log`
- `_log10`
- `_log10f`
- `_log2`
- `_log2f`
- `_logf`
- `_longjmp`
- `_lseek`
- `_lstat`
- `_mach_absolute_time`
- `_mach_task_self_`
- `_mach_timebase_info`
- `_madvise`
- `_malloc`
- `_memchr`
- `_memcmp`
- `_memcpy`
- `_memmove`
- `_memset`
- `_memset_pattern16`
- `_mkdir`
- `_mktime`
- `_mmap`
- `_modf`
- `_modff`
- `_mprotect`
- `_munmap`
- `_nanosleep`
- `_newlocale`
- `_open`
- `_opendir`
- `_os_sync_wait_on_address`
- `_os_sync_wake_by_address_all`
- `_os_sync_wake_by_address_any`
- `_os_unfair_lock_lock_with_flags`
- `_os_unfair_lock_trylock`
- `_os_unfair_lock_unlock`
- `_pathconf`
- `_pclose`
- `_perror`
- `_pipe`
- `_popen`
- `_pow`
- `_powf`
- `_pread`
- `_printf`
- `_pthread_attr_destroy`
- `_pthread_attr_getinheritsched`
- `_pthread_attr_getschedparam`
- `_pthread_attr_init`
- `_pthread_attr_setdetachstate`
- `_pthread_attr_setinheritsched`
- `_pthread_attr_setschedparam`
- `_pthread_attr_setschedpolicy`
- `_pthread_attr_setstacksize`
- `_pthread_cancel`
- `_pthread_cond_broadcast`
- `_pthread_cond_destroy`
- `_pthread_cond_init`
- `_pthread_cond_signal`
- `_pthread_cond_timedwait`
- `_pthread_cond_wait`
- `_pthread_condattr_destroy`
- `_pthread_condattr_init`
- `_pthread_create`
- `_pthread_detach`
- `_pthread_equal`
- `_pthread_exit`
- `_pthread_getspecific`
- `_pthread_join`
- `_pthread_key_create`
- `_pthread_key_delete`
- `_pthread_mach_thread_np`
- `_pthread_mutex_destroy`
- `_pthread_mutex_init`
- `_pthread_mutex_lock`
- `_pthread_mutex_trylock`
- `_pthread_mutex_unlock`
- `_pthread_mutexattr_destroy`
- `_pthread_mutexattr_init`
- `_pthread_mutexattr_setprotocol`
- `_pthread_mutexattr_settype`
- `_pthread_once`
- `_pthread_rwlock_destroy`
- `_pthread_rwlock_init`
- `_pthread_rwlock_rdlock`
- `_pthread_rwlock_unlock`
- `_pthread_rwlock_wrlock`
- `_pthread_self`
- `_pthread_set_qos_class_self_np`
- `_pthread_setname_np`
- `_pthread_setschedparam`
- `_pthread_setspecific`
- `_puts`
- `_pwrite`
- `_qsort`
- `_rand`
- `_read`
- `_readdir`
- `_readlink`
- `_realloc`
- `_realpath$DARWIN_EXTSN`
- `_remainderf`
- `_remove`
- `_rename`
- `_rewind`
- `_rmdir`
- `_sched_get_priority_max`
- `_sched_get_priority_min`
- `_sched_yield`
- `_semaphore_create`
- `_semaphore_destroy`
- `_semaphore_signal`
- `_semaphore_wait`
- `_setjmp`
- `_setlocale`
- `_sin`
- `_sinf`
- `_sleep`
- `_snprintf`
- `_sprintf`
- `_sscanf`
- `_stat`
- `_statvfs`
- `_strcasecmp`
- `_strcat`
- `_strchr`
- `_strcmp`
- `_strcpy`
- `_strdup`
- `_strerror`
- `_strerror_r`
- `_strftime`
- `_strlen`
- `_strncasecmp`
- `_strncat`
- `_strncmp`
- `_strncpy`
- `_strnlen`
- `_strpbrk`
- `_strrchr`
- `_strstr`
- `_strtod`
- `_strtod_l`
- `_strtok`
- `_strtol`
- `_strtoll`
- `_strtoul`
- `_strtoull`
- `_syscall`
- `_sysconf`
- `_sysctl`
- `_sysctlbyname`
- `_tan`
- `_tanf`
- `_thread_policy_set`
- `_time`
- `_timegm`
- `_timezone`
- `_truncate`
- `_tzname`
- `_tzset`
- `_ungetc`
- `_unlink`
- `_usleep`
- `_utime`
- `_vsnprintf`
- `_vsscanf`
- `_vswprintf`
- `_wcslen`
- `_wcstombs`
- `_write`

### `/usr/lib/libc++.1.dylib` (203)

- `__ZNKSt11logic_error4whatEv`
- `__ZNKSt13runtime_error4whatEv`
- `__ZNKSt3__110error_code7messageEv`
- `__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE4findEcm`
- `__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE5rfindEcm`
- `__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7compareEPKc`
- `__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7compareEmmRKS5_mm`
- `__ZNKSt3__114error_category10equivalentERKNS_10error_codeEi`
- `__ZNKSt3__114error_category10equivalentEiRKNS_15error_conditionE`
- `__ZNKSt3__114error_category23default_error_conditionEi`
- `__ZNKSt3__115basic_stringbufIcNS_11char_traitsIcEENS_9allocatorIcEEE3strEv`
- `__ZNKSt3__119__shared_weak_count13__get_deleterERKSt9type_info`
- `__ZNKSt3__123__match_any_but_newlineIcE6__execERNS_7__stateIcEE`
- `__ZNKSt3__14__fs10filesystem4path10__filenameEv`
- `__ZNKSt3__14__fs10filesystem4path13__parent_pathEv`
- `__ZNKSt3__14__fs10filesystem4path6__stemEv`
- `__ZNKSt3__14__fs10filesystem4path9__compareENS_17basic_string_viewIcNS_11char_traitsIcEEEE`
- `__ZNKSt3__16locale4nameEv`
- `__ZNKSt3__16locale9has_facetERNS0_2idE`
- `__ZNKSt3__16locale9use_facetERNS0_2idE`
- `__ZNKSt3__18ios_base6getlocEv`
- `__ZNKSt3__18time_getIcNS_19istreambuf_iteratorIcNS_11char_traitsIcEEEEE3getES4_S4_RNS_8ios_baseERjP2tmPKcSC_`
- `__ZNSt11logic_errorC1EPKc`
- `__ZNSt11logic_errorC1ERKNSt3__112basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEE`
- `__ZNSt11logic_errorC1ERKS_`
- `__ZNSt11logic_errorC2EPKc`
- `__ZNSt11logic_errorC2ERKS_`
- `__ZNSt11logic_errorD1Ev`
- `__ZNSt11logic_errorD2Ev`
- `__ZNSt12domain_errorD1Ev`
- `__ZNSt12length_errorD1Ev`
- `__ZNSt12out_of_rangeD1Ev`
- `__ZNSt13runtime_errorC1EPKc`
- `__ZNSt13runtime_errorC2EPKc`
- `__ZNSt13runtime_errorD1Ev`
- `__ZNSt13runtime_errorD2Ev`
- `__ZNSt20bad_array_new_lengthC1Ev`
- `__ZNSt20bad_array_new_lengthD1Ev`
- `__ZNSt3__111__call_onceERVmPvPFvS2_E`
- `__ZNSt3__111regex_errorC1ENS_15regex_constants10error_typeE`
- `__ZNSt3__111regex_errorD1Ev`
- `__ZNSt3__112__get_sp_mutEPKv`
- `__ZNSt3__112__next_primeEm`
- `__ZNSt3__112bad_weak_ptrD1Ev`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE5eraseEmm`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKc`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKcm`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEmc`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6insertEmPKc`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6insertEmPKcm`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6resizeEmc`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7replaceEmmPKcm`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7reserveEm`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE9__grow_byEmmmmmm`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE9push_backEc`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEED1Ev`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEaSERKS5_`
- `__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEaSEc`
- `__ZNSt3__112system_errorC1ENS_10error_codeE`
- `__ZNSt3__112system_errorC1ENS_10error_codeEPKc`
- `__ZNSt3__112system_errorD1Ev`
- `__ZNSt3__113basic_filebufIcNS_11char_traitsIcEEE4openEPKcj`
- `__ZNSt3__113basic_filebufIcNS_11char_traitsIcEEEC1Ev`
- `__ZNSt3__113basic_filebufIcNS_11char_traitsIcEEED1Ev`
- `__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEE6sentryC1ERS3_b`
- `__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEED2Ev`
- `__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEErsERj`
- `__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEE3putEc`
- `__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEE5flushEv`
- `__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEE6sentryC1ERS3_`
- `__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEE6sentryD1Ev`
- `__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEED2Ev`
- `__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEPNS_15basic_streambufIcS2_EE`
- `__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEi`
- `__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEx`
- `__ZNSt3__113random_deviceC1ERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE`
- `__ZNSt3__113random_deviceD1Ev`
- `__ZNSt3__113random_deviceclEv`
- `__ZNSt3__114basic_iostreamIcNS_11char_traitsIcEEED2Ev`
- `__ZNSt3__114error_categoryD2Ev`
- `__ZNSt3__115__get_classnameEPKcb`
- `__ZNSt3__115__thread_structC1Ev`
- `__ZNSt3__115__thread_structD1Ev`
- `__ZNSt3__115basic_stringbufIcNS_11char_traitsIcEENS_9allocatorIcEEE3strERKNS_12basic_stringIcS2_S4_EE`
- `__ZNSt3__115system_categoryEv`
- `__ZNSt3__116generic_categoryEv`
- `__ZNSt3__117__assoc_sub_state4waitEv`
- `__ZNSt3__117bad_function_callD1Ev`
- `__ZNSt3__118condition_variable10notify_allEv`
- `__ZNSt3__118condition_variable10notify_oneEv`
- `__ZNSt3__118condition_variable4waitERNS_11unique_lockINS_5mutexEEE`
- `__ZNSt3__118condition_variableD1Ev`
- `__ZNSt3__118shared_timed_mutex11lock_sharedEv`
- `__ZNSt3__118shared_timed_mutex13unlock_sharedEv`
- `__ZNSt3__118shared_timed_mutex4lockEv`
- `__ZNSt3__118shared_timed_mutex6unlockEv`
- `__ZNSt3__118shared_timed_mutex8try_lockEv`
- `__ZNSt3__118shared_timed_mutexC1Ev`
- `__ZNSt3__119__shared_mutex_base11lock_sharedEv`
- `__ZNSt3__119__shared_mutex_base13unlock_sharedEv`
- `__ZNSt3__119__shared_mutex_base4lockEv`
- `__ZNSt3__119__shared_mutex_base6unlockEv`
- `__ZNSt3__119__shared_mutex_baseC1Ev`
- `__ZNSt3__119__shared_weak_count14__release_weakEv`
- `__ZNSt3__119__shared_weak_count4lockEv`
- `__ZNSt3__119__shared_weak_countD2Ev`
- `__ZNSt3__119__thread_local_dataEv`
- `__ZNSt3__120__get_collation_nameEPKc`
- `__ZNSt3__120__throw_system_errorEiPKc`
- `__ZNSt3__122__libcpp_verbose_abortEPKcz`
- `__ZNSt3__14__fs10filesystem8__statusERKNS1_4pathEPNS_10error_codeE`
- `__ZNSt3__15alignEmmRPvRm`
- `__ZNSt3__15ctypeIcE2idE`
- `__ZNSt3__15ctypeIwE2idE`
- `__ZNSt3__15mutex4lockEv`
- `__ZNSt3__15mutex6unlockEv`
- `__ZNSt3__15mutexD1Ev`
- `__ZNSt3__16__sortIRNS_6__lessIaaEEPaEEvT0_S5_T_`
- `__ZNSt3__16__sortIRNS_6__lessIddEEPdEEvT0_S5_T_`
- `__ZNSt3__16__sortIRNS_6__lessIffEEPfEEvT0_S5_T_`
- `__ZNSt3__16__sortIRNS_6__lessIhhEEPhEEvT0_S5_T_`
- `__ZNSt3__16__sortIRNS_6__lessIiiEEPiEEvT0_S5_T_`
- `__ZNSt3__16__sortIRNS_6__lessIjjEEPjEEvT0_S5_T_`
- `__ZNSt3__16__sortIRNS_6__lessIssEEPsEEvT0_S5_T_`
- `__ZNSt3__16__sortIRNS_6__lessIttEEPtEEvT0_S5_T_`
- `__ZNSt3__16__sortIRNS_6__lessIxxEEPxEEvT0_S5_T_`
- `__ZNSt3__16__sortIRNS_6__lessIyyEEPyEEvT0_S5_T_`
- `__ZNSt3__16chrono12steady_clock3nowEv`
- `__ZNSt3__16chrono12system_clock11from_time_tEl`
- `__ZNSt3__16chrono12system_clock3nowEv`
- `__ZNSt3__16chrono12system_clock9to_time_tERKNS0_10time_pointIS1_NS0_8durationIxNS_5ratioILl1ELl1000000EEEEEEE`
- `__ZNSt3__16futureIvED1Ev`
- `__ZNSt3__16locale5facet16__on_zero_sharedEv`
- `__ZNSt3__16locale5facetD2Ev`
- `__ZNSt3__16localeC1ERKS0_`
- `__ZNSt3__16localeC1Ev`
- `__ZNSt3__16localeD1Ev`
- `__ZNSt3__16localeaSERKS0_`
- `__ZNSt3__16stoullERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPmi`
- `__ZNSt3__16thread4joinEv`
- `__ZNSt3__16thread6detachEv`
- `__ZNSt3__16threadD1Ev`
- `__ZNSt3__17collateIcE2idE`
- `__ZNSt3__17promiseIvE10get_futureEv`
- `__ZNSt3__17promiseIvE9set_valueEv`
- `__ZNSt3__17promiseIvEC1Ev`
- `__ZNSt3__17promiseIvED1Ev`
- `__ZNSt3__18__sp_mut4lockEv`
- `__ZNSt3__18__sp_mut6unlockEv`
- `__ZNSt3__18ios_base33__set_badbit_and_consider_rethrowEv`
- `__ZNSt3__18ios_base4initEPv`
- `__ZNSt3__18ios_base5clearEj`
- `__ZNSt3__18numpunctIcE2idE`
- `__ZNSt3__18time_getIcNS_19istreambuf_iteratorIcNS_11char_traitsIcEEEEE2idE`
- `__ZNSt3__19basic_iosIcNS_11char_traitsIcEEED2Ev`
- `__ZNSt3__19to_stringEi`
- `__ZNSt3__19to_stringEj`
- `__ZNSt3__19to_stringEl`
- `__ZNSt3__19to_stringEm`
- `__ZNSt3__19to_stringEx`
- `__ZNSt3__19to_stringEy`
- `__ZNSt3__1plIcNS_11char_traitsIcEENS_9allocatorIcEEEENS_12basic_stringIT_T0_T1_EEPKS6_RKS9_`
- `__ZNSt9bad_allocC1Ev`
- `__ZNSt9bad_allocD1Ev`
- `__ZNSt9exceptionD2Ev`
- `__ZSt7nothrow`
- `__ZSt9terminatev`
- `__ZTINSt3__111regex_errorE`
- `__ZTINSt3__112bad_weak_ptrE`
- `__ZTINSt3__114error_categoryE`
- `__ZTINSt3__119__shared_weak_countE`
- `__ZTINSt3__16locale5facetE`
- `__ZTISt13runtime_error`
- `__ZTTNSt3__114basic_ifstreamIcNS_11char_traitsIcEEEE`
- `__ZTTNSt3__114basic_ofstreamIcNS_11char_traitsIcEEEE`
- `__ZTTNSt3__118basic_stringstreamIcNS_11char_traitsIcEENS_9allocatorIcEEEE`
- `__ZTVN10__cxxabiv117__class_type_infoE`
- `__ZTVN10__cxxabiv120__si_class_type_infoE`
- `__ZTVN10__cxxabiv121__vmi_class_type_infoE`
- `__ZTVNSt3__112bad_weak_ptrE`
- `__ZTVNSt3__114basic_ifstreamIcNS_11char_traitsIcEEEE`
- `__ZTVNSt3__114basic_ofstreamIcNS_11char_traitsIcEEEE`
- `__ZTVNSt3__115basic_streambufIcNS_11char_traitsIcEEEE`
- `__ZTVNSt3__115basic_stringbufIcNS_11char_traitsIcEENS_9allocatorIcEEEE`
- `__ZTVNSt3__117bad_function_callE`
- `__ZTVNSt3__118basic_stringstreamIcNS_11char_traitsIcEENS_9allocatorIcEEEE`
- `__ZTVSt12domain_error`
- `__ZTVSt12length_error`
- `__ZTVSt12out_of_range`
- `___cxa_allocate_exception`
- `___cxa_bad_typeid`
- `___cxa_begin_catch`
- `___cxa_end_catch`
- `___cxa_free_exception`
- `___cxa_guard_abort`
- `___cxa_guard_acquire`
- `___cxa_guard_release`
- `___cxa_pure_virtual`
- `___cxa_rethrow`
- `___cxa_throw`
- `___dynamic_cast`
- `___gxx_personality_v0`

### `/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation` (44)

- `_CFAllocatorGetDefault`
- `_CFArrayCreate`
- `_CFArrayGetCount`
- `_CFArrayGetValueAtIndex`
- `_CFBundleGetVersionNumber`
- `_CFDataGetBytePtr`
- `_CFDataGetLength`
- `_CFDataGetTypeID`
- `_CFDictionaryCreate`
- `_CFDictionaryGetValueIfPresent`
- `_CFGetTypeID`
- `_CFLocaleCopyPreferredLanguages`
- `_CFNumberGetTypeID`
- `_CFNumberGetValue`
- `_CFRelease`
- `_CFStreamCreateBoundPair`
- `_CFStringCreateWithBytes`
- `_CFStringCreateWithCString`
- `_CFStringCreateWithCharacters`
- `_CFStringGetBytes`
- `_CFStringGetCString`
- `_CFStringGetLength`
- `_CFStringGetMaximumSizeForEncoding`
- `_NSDefaultRunLoopMode`
- `_NSRunLoopCommonModes`
- `_OBJC_CLASS_$_NSArray`
- `_OBJC_CLASS_$_NSData`
- `_OBJC_CLASS_$_NSDate`
- `_OBJC_CLASS_$_NSDictionary`
- `_OBJC_CLASS_$_NSMutableArray`
- `_OBJC_CLASS_$_NSMutableData`
- `_OBJC_CLASS_$_NSMutableDictionary`
- `_OBJC_CLASS_$_NSRunLoop`
- `_OBJC_CLASS_$_NSTimer`
- `_OBJC_CLASS_$_NSURL`
- `_OBJC_EHTYPE_$_NSException`
- `___CFConstantStringClassReference`
- `___NSArray0__`
- `___NSArray0__struct`
- `_kCFAllocatorDefault`
- `_kCFBooleanTrue`
- `_kCFTypeArrayCallBacks`
- `_kCFTypeDictionaryKeyCallBacks`
- `_kCFTypeDictionaryValueCallBacks`

### `/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation` (43)

- `_NSBundleDidLoadNotification` *(weak)*
- `_NSBundleResourceRequestLowDiskSpaceNotification` *(weak)*
- `_NSCocoaErrorDomain` *(weak)*
- `_NSDebugDescriptionErrorKey` *(weak)*
- `_NSEqualSizes`
- `_NSFilePathErrorKey` *(weak)*
- `_NSHelpAnchorErrorKey` *(weak)*
- `_NSIsEmptyRect`
- `_NSLocalizedDescriptionKey` *(weak)*
- `_NSLocalizedFailureErrorKey` *(weak)*
- `_NSLocalizedFailureReasonErrorKey` *(weak)*
- `_NSLocalizedRecoveryOptionsErrorKey` *(weak)*
- `_NSLocalizedRecoverySuggestionErrorKey` *(weak)*
- `_NSLog`
- `_NSMachErrorDomain` *(weak)*
- `_NSOSStatusErrorDomain`
- `_NSPOSIXErrorDomain` *(weak)*
- `_NSPointInRect`
- `_NSProcessInfoPowerStateDidChangeNotification` *(weak)*
- `_NSProcessInfoThermalStateDidChangeNotification` *(weak)*
- `_NSRecoveryAttempterErrorKey` *(weak)*
- `_NSStringEncodingErrorKey` *(weak)*
- `_NSTemporaryDirectory`
- `_NSURLErrorKey` *(weak)*
- `_NSUnderlyingErrorKey` *(weak)*
- `_NSZeroRect`
- `_OBJC_CLASS_$_NSAttributedString`
- `_OBJC_CLASS_$_NSCharacterSet`
- `_OBJC_CLASS_$_NSConstantIntegerNumber`
- `_OBJC_CLASS_$_NSError`
- `_OBJC_CLASS_$_NSFileManager`
- `_OBJC_CLASS_$_NSHTTPURLResponse`
- `_OBJC_CLASS_$_NSMutableURLRequest`
- `_OBJC_CLASS_$_NSNotificationCenter`
- `_OBJC_CLASS_$_NSNumber`
- `_OBJC_CLASS_$_NSOperationQueue`
- `_OBJC_CLASS_$_NSProcessInfo`
- `_OBJC_CLASS_$_NSString`
- `_OBJC_CLASS_$_NSThread`
- `_OBJC_CLASS_$_NSURLSession`
- `_OBJC_CLASS_$_NSURLSessionConfiguration`
- `_OBJC_CLASS_$_NSUUID`
- `_OBJC_CLASS_$_NSValue`

### `/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit` (36)

- `_NSApp`
- `_NSApplicationDidChangeScreenParametersNotification`
- `_NSApplicationDidResignActiveNotification`
- `_NSEventTrackingRunLoopMode`
- `_NSFontAttributeName`
- `_NSForegroundColorAttributeName`
- `_NSImageHintInterpolation`
- `_NSRectFill`
- `_NSWindowDidBecomeKeyNotification`
- `_NSWindowDidResignKeyNotification`
- `_NSWindowDidResizeNotification`
- `_NSWindowWillCloseNotification`
- `_NSWindowWillExitFullScreenNotification`
- `_OBJC_CLASS_$_NSApplication`
- `_OBJC_CLASS_$_NSBezierPath`
- `_OBJC_CLASS_$_NSButton`
- `_OBJC_CLASS_$_NSColor`
- `_OBJC_CLASS_$_NSCursor`
- `_OBJC_CLASS_$_NSEvent`
- `_OBJC_CLASS_$_NSFont`
- `_OBJC_CLASS_$_NSImage`
- `_OBJC_CLASS_$_NSMenu`
- `_OBJC_CLASS_$_NSScreen`
- `_OBJC_CLASS_$_NSScrollView`
- `_OBJC_CLASS_$_NSScroller`
- `_OBJC_CLASS_$_NSTextView`
- `_OBJC_CLASS_$_NSTrackingArea`
- `_OBJC_CLASS_$_NSView`
- `_OBJC_CLASS_$_NSWindow`
- `_OBJC_CLASS_$_NSWindowController`
- `_OBJC_CLASS_$_NSWorkspace`
- `_OBJC_METACLASS_$_NSButton`
- `_OBJC_METACLASS_$_NSScroller`
- `_OBJC_METACLASS_$_NSView`
- `_OBJC_METACLASS_$_NSWindow`
- `_OBJC_METACLASS_$_NSWindowController`

### `/System/Library/Frameworks/Metal.framework/Versions/A/Metal` (32)

- `_MTLBinaryArchiveDomain` *(weak)*
- `_MTLCommandBufferEncoderInfoErrorKey` *(weak)*
- `_MTLCommonCounterClipperInvocations` *(weak)*
- `_MTLCommonCounterClipperPrimitivesOut` *(weak)*
- `_MTLCommonCounterComputeKernelInvocations` *(weak)*
- `_MTLCommonCounterFragmentCycles` *(weak)*
- `_MTLCommonCounterFragmentInvocations` *(weak)*
- `_MTLCommonCounterFragmentsPassed` *(weak)*
- `_MTLCommonCounterPostTessellationVertexCycles` *(weak)*
- `_MTLCommonCounterPostTessellationVertexInvocations` *(weak)*
- `_MTLCommonCounterRenderTargetWriteCycles` *(weak)*
- `_MTLCommonCounterSetStageUtilization` *(weak)*
- `_MTLCommonCounterSetStatistic` *(weak)*
- `_MTLCommonCounterSetTimestamp` *(weak)*
- `_MTLCommonCounterTessellationCycles` *(weak)*
- `_MTLCommonCounterTessellationInputPatches` *(weak)*
- `_MTLCommonCounterTimestamp` *(weak)*
- `_MTLCommonCounterTotalCycles` *(weak)*
- `_MTLCommonCounterVertexCycles` *(weak)*
- `_MTLCommonCounterVertexInvocations` *(weak)*
- `_MTLCopyAllDevices`
- `_MTLCopyAllDevicesWithObserver`
- `_MTLCounterErrorDomain` *(weak)*
- `_MTLCreateSystemDefaultDevice`
- `_MTLIOErrorDomain` *(weak)*
- `_MTLLogStateErrorDomain` *(weak)*
- `_MTLRemoveDeviceObserver`
- `_MTLTensorDomain` *(weak)*
- `_NSDeviceCertificationiPhonePerformanceGaming` *(weak)*
- `_NSProcessInfoPerformanceProfileDidChangeNotification` *(weak)*
- `_NSProcessPerformanceProfileDefault` *(weak)*
- `_NSProcessPerformanceProfileSustained` *(weak)*

### `/usr/lib/libobjc.A.dylib` (32)

- `_OBJC_CLASS_$_NSObject`
- `_OBJC_METACLASS_$_NSObject`
- `___objc_personality_v0`
- `__objc_empty_cache`
- `_objc_alloc`
- `_objc_alloc_init`
- `_objc_autorelease`
- `_objc_autoreleasePoolPop`
- `_objc_autoreleasePoolPush`
- `_objc_autoreleaseReturnValue`
- `_objc_begin_catch`
- `_objc_copyStruct`
- `_objc_end_catch`
- `_objc_enumerationMutation`
- `_objc_getAssociatedObject`
- `_objc_getProperty`
- `_objc_getProtocol`
- `_objc_lookUpClass`
- `_objc_msgSend`
- `_objc_msgSendSuper2`
- `_objc_opt_class`
- `_objc_opt_isKindOfClass`
- `_objc_opt_respondsToSelector`
- `_objc_release`
- `_objc_retain`
- `_objc_retainAutorelease`
- `_objc_retainAutoreleasedReturnValue`
- `_objc_setAssociatedObject`
- `_objc_setProperty_atomic`
- `_objc_setProperty_nonatomic`
- `_objc_storeStrong`
- `_sel_registerName`

### `/System/Library/Frameworks/CoreGraphics.framework/Versions/A/CoreGraphics` (32)

- `_CGAssociateMouseAndMouseCursorPosition`
- `_CGColorGetConstantColor`
- `_CGColorSpaceCopyICCData`
- `_CGColorSpaceCreateWithName`
- `_CGColorSpaceRelease`
- `_CGDisplayBounds`
- `_CGDisplayCopyAllDisplayModes`
- `_CGDisplayCopyDisplayMode`
- `_CGDisplayIOServicePort`
- `_CGDisplayIsBuiltin`
- `_CGDisplayIsInMirrorSet`
- `_CGDisplayModeGetHeight`
- `_CGDisplayModeGetIOFlags`
- `_CGDisplayModeGetPixelHeight`
- `_CGDisplayModeGetPixelWidth`
- `_CGDisplayModeGetRefreshRate`
- `_CGDisplayModeGetWidth`
- `_CGDisplayModeIsUsableForDesktopGUI`
- `_CGDisplayModeRelease`
- `_CGDisplayModelNumber`
- `_CGDisplayPixelsHigh`
- `_CGDisplayPixelsWide`
- `_CGDisplaySerialNumber`
- `_CGDisplayVendorNumber`
- `_CGEventSourceCreate`
- `_CGEventSourceSetLocalEventsSuppressionInterval`
- `_CGGetActiveDisplayList`
- `_CGMainDisplayID`
- `_CGWarpMouseCursorPosition`
- `_kCGColorBlack`
- `_kCGColorSpaceITUR_2100_PQ`
- `_kCGDisplayShowDuplicateLowResolutionModes`

### `@executable_path/../Frameworks/libBink2MacArm64.dylib` (21)

- `_BinkClose`
- `_BinkDoFrameAsyncMulti`
- `_BinkDoFrameAsyncWait`
- `_BinkFreeGlobals`
- `_BinkGetFrameBuffersInfo`
- `_BinkGetKeyFrame`
- `_BinkGetSummary`
- `_BinkGoto`
- `_BinkNextFrame`
- `_BinkOpenWithOptions`
- `_BinkPause`
- `_BinkRegisterFrameBuffers`
- `_BinkRequestStopAsyncThread`
- `_BinkSetMemory`
- `_BinkSetOSFileCallbacks`
- `_BinkSetSoundOnOff`
- `_BinkSetWillLoop`
- `_BinkShouldSkip`
- `_BinkStartAsyncThread`
- `_BinkWait`
- `_BinkWaitStopAsyncThread`

### `/usr/lib/libcurl.4.dylib` (16)

- `_curl_easy_cleanup`
- `_curl_easy_getinfo`
- `_curl_easy_init`
- `_curl_easy_perform`
- `_curl_easy_setopt`
- `_curl_easy_strerror`
- `_curl_global_cleanup`
- `_curl_global_init_mem`
- `_curl_multi_add_handle`
- `_curl_multi_cleanup`
- `_curl_multi_info_read`
- `_curl_multi_init`
- `_curl_multi_perform`
- `_curl_multi_remove_handle`
- `_curl_slist_append`
- `_curl_slist_free_all`

### `/System/Library/Frameworks/AudioToolbox.framework/Versions/A/AudioToolbox` (15)

- `_AUGraphAddNode`
- `_AUGraphClose`
- `_AUGraphConnectNodeInput`
- `_AUGraphInitialize`
- `_AUGraphNodeInfo`
- `_AUGraphOpen`
- `_AUGraphSetNodeInputCallback`
- `_AUGraphStart`
- `_AUGraphStop`
- `_AudioOutputUnitStop`
- `_AudioUnitSetParameter`
- `_AudioUnitSetProperty`
- `_AudioUnitUninitialize`
- `_DisposeAUGraph`
- `_NewAUGraph`

### `/System/Library/Frameworks/IOKit.framework/Versions/A/IOKit` (15)

- `_IODisplayCreateInfoDictionary`
- `_IODisplayGetFloatParameter`
- `_IOIteratorNext`
- `_IONotificationPortCreate`
- `_IONotificationPortDestroy`
- `_IONotificationPortSetDispatchQueue`
- `_IOObjectRelease`
- `_IORegistryEntryCreateCFProperty`
- `_IORegistryEntryIDMatching`
- `_IORegistryEntrySearchCFProperty`
- `_IOServiceAddInterestNotification`
- `_IOServiceGetMatchingService`
- `_IOServiceGetMatchingServices`
- `_IOServiceMatching`
- `_kIOMainPortDefault`

### `/System/Library/Frameworks/GameController.framework/Versions/A/GameController` (11)

- `_GCControllerDidConnectNotification`
- `_GCControllerDidDisconnectNotification`
- `_GCHapticsLocalityDefault` *(weak)*
- `_GCMouseDidConnectNotification`
- `_GCMouseDidDisconnectNotification`
- `_GCProductCategoryDualSense`
- `_GCProductCategoryDualShock4`
- `_GCProductCategoryXboxOne`
- `_OBJC_CLASS_$_GCController`
- `_OBJC_CLASS_$_GCDualSenseGamepad`
- `_OBJC_CLASS_$_GCDualShockGamepad`

### `@rpath/libREDGalaxy64.dylib` (10)

- `__ZN9redgalaxy3api11ProcessDataEv`
- `__ZN9redgalaxy3api12CloudStorageEv`
- `__ZN9redgalaxy3api17ListenerRegistrarEv`
- `__ZN9redgalaxy3api4InitERKNS0_11InitOptionsE`
- `__ZN9redgalaxy3api4UserEv`
- `__ZN9redgalaxy3api5UtilsEv`
- `__ZN9redgalaxy3api7FriendsEv`
- `__ZN9redgalaxy3api8GetErrorEv`
- `__ZN9redgalaxy3api8ShutdownEv`
- `__ZN9redgalaxy3api9TelemetryEv`

### `/System/Library/Frameworks/CoreHaptics.framework/Versions/A/CoreHaptics` (8)

- `_CHHapticDynamicParameterIDHapticIntensityControl` *(weak)*
- `_CHHapticEventParameterIDHapticIntensity` *(weak)*
- `_CHHapticEventTypeHapticContinuous` *(weak)*
- `_OBJC_CLASS_$_CHHapticDynamicParameter` *(weak)*
- `_OBJC_CLASS_$_CHHapticEngine` *(weak)*
- `_OBJC_CLASS_$_CHHapticEvent` *(weak)*
- `_OBJC_CLASS_$_CHHapticEventParameter` *(weak)*
- `_OBJC_CLASS_$_CHHapticPattern` *(weak)*

### `/System/Library/Frameworks/AVFAudio.framework/Versions/A/AVFAudio` (6)

- `_AVAudioEngineConfigurationChangeNotification`
- `_OBJC_CLASS_$_AVAudioChannelLayout`
- `_OBJC_CLASS_$_AVAudioEngine`
- `_OBJC_CLASS_$_AVAudioEnvironmentNode`
- `_OBJC_CLASS_$_AVAudioFormat`
- `_OBJC_CLASS_$_AVAudioSourceNode` *(weak)*

### `/System/Library/Frameworks/QuartzCore.framework/Versions/A/QuartzCore` (6)

- `_CACurrentMediaTime`
- `_CAFrameRateRangeMake`
- `_OBJC_CLASS_$_CAMetalDisplayLink`
- `_OBJC_CLASS_$_CAMetalLayer`
- `_kCAFilterLinear`
- `_kCAGravityResizeAspect`

### `/usr/lib/libbz2.1.0.dylib` (3)

- `_BZ2_bzDecompress`
- `_BZ2_bzDecompressEnd`
- `_BZ2_bzDecompressInit`

### `/System/Library/Frameworks/CoreAudio.framework/Versions/A/CoreAudio` (3)

- `_AudioObjectGetPropertyData`
- `_AudioObjectGetPropertyDataSize`
- `_AudioObjectSetPropertyData`

### `/System/Library/Frameworks/SystemConfiguration.framework/Versions/A/SystemConfiguration` (2)

- `_SCNetworkReachabilityCreateWithAddress`
- `_SCNetworkReachabilityGetFlags`

### `/System/Library/Frameworks/MetricKit.framework/Versions/A/MetricKit` (1)

- `_OBJC_CLASS_$_MXMetricManager`

