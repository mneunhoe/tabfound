#include <cstddef>
#include <R.h>
#include <Rinternals.h>
namespace at { namespace mps { struct MPSHooks {
  void emptyCache() const;
  size_t getCurrentAllocatedMemory() const;
  size_t getDriverAllocatedMemory() const;
}; } }
static at::mps::MPSHooks dummy;
extern "C" SEXP mps_empty_cache() { dummy.emptyCache(); return R_NilValue; }
extern "C" SEXP mps_mem() {
  SEXP r = PROTECT(Rf_allocVector(REALSXP, 2));
  REAL(r)[0] = (double) dummy.getCurrentAllocatedMemory();
  REAL(r)[1] = (double) dummy.getDriverAllocatedMemory();
  UNPROTECT(1); return r;
}
