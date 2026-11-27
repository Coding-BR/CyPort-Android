#pragma once
// Force-included into every file of libcyp_flowfg.so (tools/build_apk.py, -include): WFG and Win-FG log through
// __android_log_print (logcat), which CyPort-Android's log file never sees. The name is redirected to cyp_flowfg_log
// (flowfg_bridge.cpp), which hands each formatted line to the host's sink (ffgb_set_log) and falls back to logcat when
// none is set. Same scheme as ../lsfg/lsfg_log_redirect.h.
#include <android/log.h>

#ifdef __cplusplus
extern "C" {
#endif
int cyp_flowfg_log(int prio, const char *tag, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
#ifdef __cplusplus
}
#endif

#ifndef CYP_FLOWFG_LOG_IMPL
#define __android_log_print cyp_flowfg_log
#endif
