#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <math.h>

#include <internals/cforge.h>
#include <internals/cmat.h>

void cf_fit(cmat_t* X, cf_scaler_t* _scaler){
    if(_scaler == NULL || X == NULL) return;

    float* out_mat = malloc(X->rows * sizeof(float));
    if(out_mat == NULL) {
        free(out_mat);
        return;
    }
    
    for(size_t col = 0; col < X->cols; ++col){
        cmat_getcol(X, col, out_mat);

        float sum = 0.0f;
        for(size_t row = 0; row < X->rows; ++row){
            sum += out_mat[row];
        };

        _scaler->_mean[col] = sum / X->rows;
        
        float std_deviation_numerator = 0.0f;
        for(size_t row = 0; row < X->rows; ++row){
            float diff = out_mat[row] - _scaler->_mean[col];
            std_deviation_numerator += diff * diff;
        };

        float std = sqrt(std_deviation_numerator / (float)X->rows);
        _scaler->_std_deviation[col] = (std == 0.00f) ? 1.0f : std;
    };

    free(out_mat);
    out_mat = NULL;
}

void cf_transform(cmat_t* X, cmat_t* scaled_X, cf_scaler_t* _scaler){
    if(_scaler == NULL || scaled_X == NULL || X == NULL) return;

    scaled_X->data = calloc(X->rows * X->cols, sizeof(float));
    if(scaled_X->data == NULL){
        free(scaled_X->data);
        return;
    };

    for(size_t row = 0; row < X->rows; ++row){
        for(size_t col = 0; col < X->cols; ++col){
            scaled_X->data[row * X->cols + col] = (X->data[row * X->cols + col] - _scaler->_mean[col]) / _scaler->_std_deviation[col];
        };
    };
}

void cf_fit_transform(cmat_t* X, cmat_t* scaled_X, cf_scaler_t* _scaler){
    if(_scaler == NULL || scaled_X == NULL || X == NULL) return;

    // Fit
    cf_fit(X, _scaler);
    // Transform
    cf_transform(X, scaled_X, _scaler);
};

void cf_self_supervision(cmat_t* X, cmat_t* Y){
    if(X == NULL || Y == NULL) return;

    cmat_t* median = cmat_median(X, 0);

    free(median);
    median = NULL;
}

void cf_fourier_encode(cmat_t* X, cmat_t* encoded_X, float* frequencies, size_t frequencies_size){
    if(!frequencies || encoded_X == NULL || X == NULL) return;

    encoded_X->rows = X->rows;
    encoded_X->cols = X->cols + X->cols * frequencies_size * 2;

    cmat_mcpy(encoded_X, X, encoded_X->cols * encoded_X->rows * sizeof(float));

    for(size_t F = 0; F < frequencies_size; ++F){
        for(size_t row = 0; row < encoded_X->rows; ++row){
            // sinf() function
            for(size_t t_col = 0; t_col < X->cols; ++t_col){
                encoded_X->data[row * encoded_X->cols + X->cols + t_col*(frequencies_size*2) + F*2] = sinf(frequencies[F]*X->data[row * X->cols + t_col]);
            };

            // cosf() function
            for(size_t t_col = 0; t_col < X->cols; ++t_col){
                encoded_X->data[row * encoded_X->cols + X->cols + t_col*(frequencies_size*2) + F*2 + 1] = cosf(frequencies[F]*X->data[row * X->cols + t_col]);
            };
        };
    };
};