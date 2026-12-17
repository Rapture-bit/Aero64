#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <internals/cforge.h>

int main(void){
    printf("Allocating...\n");

    cmat_t* X = malloc(sizeof(cmat_t));
    if(!X) return -1;

    X->cols = 3;
    X->rows = 3;
    
    X->data = calloc(X->rows * X->cols, sizeof(float));
    if(!X->data) return -1;

    X->data[0] = 10;
    X->data[1] = 20;
    X->data[2] = 30;

    X->data[3] = 20;
    X->data[4] = 30;
    X->data[5] = 40;

    X->data[6] = 40;
    X->data[7] = 50;
    X->data[8] = 60;

    cmat_t* scaled_X = malloc(sizeof(cmat_t));
    if(scaled_X == NULL){
        free(scaled_X);
        return -1;
    };
    scaled_X->cols = 3;
    scaled_X->rows = 3;

    cf_scaler_t* scaler = malloc(sizeof(cf_scaler_t));
    if(scaler == NULL){
        free(scaler);
        return -1;
    }

    scaler->_mean = calloc(X->cols, sizeof(float));
    if(scaler->_mean == NULL){
        free(scaler->_mean);
        return -1;
    }

    scaler->_std_deviation = calloc(X->cols, sizeof(float));
    if(scaler->_std_deviation == NULL){
        free(scaler->_std_deviation);
        return -1;
    }

    cf_fit_transform(X, scaled_X, scaler);

    float frequencies[] = {1.00, 2.00, 4.00, 8.00};
    cmat_t* encoded_X = malloc(sizeof(cmat_t));

    printf("Cols: %ld\n", scaled_X->cols);
    cf_fourier_encode(scaled_X, encoded_X, frequencies, 4);
    printf("%f\n", encoded_X->data[5]);

    cmat_t* std = cmat_std(X, 0);
    printf("%f %f %f\n", std->data[0], std->data[1], std->data[2]);

    cmat_t* Y = malloc(sizeof(cmat_t));
    cf_self_supervision(X, Y);

    cmat_t* _mMask = cmat_mask(X, "$ < 40");
    if(_mMask){
        cmat_t* where = cmat_where(_mMask, NULL, X->data, 1.0, NAN);
        if(where){
            printf("Where: %f %f %f %f\n", where->data[0], where->data[1], where->data[2], where->data[3]);

            cmat_t* op = cmat_op(X, where, CMAT_SUB);
            if(op){};
            free(where->data);
            where->data = NULL;

            free(where);
            where = NULL;
        };

        printf("%f %f %f %f %f %f %f\n", _mMask->data[0], _mMask->data[1], _mMask->data[2], _mMask->data[3], _mMask->data[4], _mMask->data[5], _mMask->data[6]);
        free(_mMask->data);
        _mMask->data = NULL;

        free(_mMask);
        _mMask = NULL;
    };

    free(std->data);
    std = NULL;

    free(std);
    std = NULL;

    free(Y);
    Y = NULL;

    free(X->data);
    X->data = NULL;

    free(scaler->_mean);
    scaler->_mean = NULL;

    free(scaler->_std_deviation);
    scaler->_std_deviation = NULL;

    free(X);
    X = NULL;

    free(encoded_X->data);
    encoded_X->data = NULL;

    free(encoded_X);
    encoded_X = NULL;

    free(scaled_X->data);
    scaled_X->data = NULL;

    free(scaled_X);
    scaled_X = NULL;

    free(scaler);
    scaler = NULL;
    
    return 0;
}