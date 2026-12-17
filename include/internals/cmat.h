#ifndef CMAT_H
#define CMAT_H

#include <stddef.h>

typedef struct {
    size_t rows;
    size_t cols;
    float* data;
} cmat_t;

typedef struct kd_node {
    const float* coordinates;

    struct kd_node *left;
    struct kd_node *right;
    
    size_t axis;
} kd_node_t;

typedef struct {
    size_t k;
    size_t n;

    float* data;
    kd_node_t* root;
} KDTree;

typedef struct {
    const float* query;

    const kd_node_t* best;
    double best_distance;
} KDTreeQuery;

typedef enum {
    CMAT_ADD = 0,
    CMAT_SUB,
    CMAT_DIV,
    CMAT_MUL,
    CMAT_MATMUL,
    CMAT_MOD,
    CMAT_MIN,
    CMAT_MAX,
    
    CMAT_SQRT,
    CMAT_CBRT,
    CMAT_SQR,
    CMAT_CUB
} cmat_binary_op_t;

int cmat_scmp(const cmat_t* _m1, const float _s2);
int cmat_mcmp(const cmat_t* _m1, const cmat_t* _m2);

void cmat_scpy(cmat_t* _mDst, 
              const float _sSrc);
void cmat_mcpy(cmat_t* _mDst, 
              const cmat_t* _mSrc, 
              size_t dst_size);

void cmat_getcol(const cmat_t* _mSrc, int _sCol, float* _vOut);
void cmat_getrow(const cmat_t* _mSrc, int _sRow, float* _vOut);
void cmat_sort(const cmat_t* _mSrc, 
               cmat_t* _mDst, 
               int axis);

cmat_t* cmat_rows_view(const cmat_t* _mSrc);
cmat_t* cmat_cols_view(const cmat_t* _mSrc);    
cmat_t* cmat_mask(const cmat_t* _mSrc, const char* expr);

// (condition, if_true, if_false)
cmat_t* cmat_where(const cmat_t* _mMask, 
                  const float* _mTrue, const float* _mFalse,
                  float _sTrue, float _sFalse);

cmat_t* cmat_mean(const cmat_t* _mSrc, int axis);
cmat_t* cmat_median(const cmat_t* _mSrc, int axis);
cmat_t* cmat_std(const cmat_t* _mSrc, int axis);

cmat_t* cmat_unary_op();
cmat_t* cmat_binary_op(const cmat_t* _m_a, const cmat_t* _m_b, cmat_binary_op_t op);
cmat_t* cmat_percentile();

KDTree CDKTree(cmat_t* _mSrc);

#endif