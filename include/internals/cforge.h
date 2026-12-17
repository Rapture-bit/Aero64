#ifndef CFORGE_H
#define CFORGE_H

#include <stdint.h>
#include <stddef.h>

#include "cmat.h"

typedef struct {
    float* _mean;
    float* _std_deviation;
} cf_scaler_t;

void cf_fit(cmat_t* X, cf_scaler_t* _scaler);
void cf_transform(cmat_t* X, cmat_t* scaled_X, cf_scaler_t* _scaler);
void cf_fit_transform(cmat_t* X, cmat_t* scaled_X, cf_scaler_t* _scaler);

void cf_self_supervision(cmat_t* X, cmat_t* Y);

void cf_fourier_encode(cmat_t* X, cmat_t* encoded_X, float* frequencies, size_t n_frequencies);

#endif