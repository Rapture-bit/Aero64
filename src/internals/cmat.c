#include <internals/cmat.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

void cmat_mcpy(cmat_t* _mDst, const cmat_t* _mSrc, size_t dst_size){
    if(_mSrc == NULL || _mDst == NULL || dst_size == 0) return;

    if(_mDst->rows == 0) {
        _mDst->rows = _mSrc->rows;
    };

    if(_mDst->cols == 0){
        _mDst->cols = _mSrc->cols;
    };
    
    const size_t size_needed = _mSrc->rows * _mSrc->cols * sizeof(*_mDst->data);
    if(dst_size < size_needed){
        return; // ERROR
    };

    _mDst->data = malloc(dst_size);
    if(_mDst->data == NULL){
        return;
    };

    for(size_t row = 0; row < _mDst->rows; ++row){
        for(size_t t_col = 0; t_col < _mDst->cols; ++t_col){
            _mDst->data[row * _mDst->cols + t_col] = _mSrc->data[row * _mSrc->cols + t_col];
        };
    };
};

void cmat_scpy(cmat_t* _mDst, const float _sSrc){
    if(_mDst == NULL || isnan(_sSrc)) return;
    
    for(size_t row = 0; row < _mDst->rows; ++row){
        for(size_t t_col = 0; t_col < _mDst->cols; ++t_col){
            _mDst->data[row * _mDst->cols + t_col] = (float)_sSrc;
        };
    };
}

int cmat_scmp(const cmat_t* _m1, const float _s2){
    if(_m1 == NULL || isnan(_s2)) return -1;

    int cond = 1;
    for(size_t row = 0; row < _m1->rows; ++row){
        for(size_t t_col = 0; t_col < _m1->cols; ++t_col){
            if(_m1->data[row * _m1->cols + t_col] != _s2){
                cond = 0;
                break;
            };
        };
    };

    return cond;
};

int cmat_mcmp(const cmat_t* _m1, const cmat_t* _m2){
    if(_m1 == NULL || _m2 == NULL) return -1;
    if(_m1->rows != _m2->rows || _m1->cols || _m2->cols) return -1;

    int cond = 1;
    for(size_t row = 0; row < _m1->rows; ++row){
        for(size_t t_col = 0; t_col < _m1->cols; ++t_col){
            if(_m1->data[row * _m1->cols + t_col] != _m2->data[row * _m2->cols + t_col]){
                cond = 0;
                break;
            };
        };
    };

    return cond;
};

void cmat_getcol(const cmat_t* _mSrc, int _sCol, float* _vOut){
    if(_mSrc == NULL || _mSrc->data == NULL) return;
    for(size_t row = 0; row < _mSrc->rows; ++row){
        _vOut[row] = _mSrc->data[row * _mSrc->cols + _sCol];
    };
};

void cmat_getrow(const cmat_t* _mSrc, int _sRow, float* _vOut){
    if(_mSrc == NULL || _mSrc->data == NULL) return;
    for(size_t col = 0; col < _mSrc->cols; ++col){
        _vOut[col] = _mSrc->data[_sRow * _mSrc->cols + col];
    };
};

int _compare_fn(const void* _a, const void* _b){
    return (*(const float*)_a > *(const float*)_b) - (*(const float*)_a < *(const float*)_b);
};
void cmat_sort(const cmat_t* _mSrc, cmat_t* _mDst, int axis){
    if(_mSrc == NULL || _mSrc->data == NULL || axis > 1) return;

    _mDst->data = calloc(_mSrc->rows * _mSrc->cols, sizeof(*_mDst->data));

    float* _mOut = malloc((axis == 0 ? _mSrc->rows : _mSrc->cols) * sizeof(*_mDst->data));
    if(_mOut == NULL) return;

    if(axis == 0){
        for(size_t col = 0; col < _mSrc->cols; ++col){
            cmat_getcol(_mSrc, col, _mOut);
            qsort(_mOut, _mSrc->rows, sizeof(*_mDst->data), _compare_fn);
            for(size_t row = 0; row < _mSrc->rows; ++row){
                _mDst->data[row * _mSrc->cols + col] = _mOut[row];
            };
        };
    };

    if(axis == 1){
        for(size_t row = 0; row < _mSrc->rows; ++row){
            cmat_getrow(_mSrc, row, _mOut);
            qsort(_mOut, _mSrc->cols, sizeof(*_mDst->data), _compare_fn);
            for(size_t col = 0; col < _mSrc->cols; ++col){
                _mDst->data[row * _mSrc->cols + col] = _mOut[col];
            };
        };
    };

    free(_mOut);
    _mOut = NULL;
};

cmat_t* cmat_mean(const cmat_t* _mSrc, int axis){
    if(_mSrc == NULL || _mSrc->data == NULL || axis > 1) return NULL;

    float* mean_data = malloc((axis == 0 ? _mSrc->cols : (axis == 1 ? _mSrc->rows : 0)) * sizeof(*_mSrc->data));
    if(mean_data == NULL) return NULL;

    size_t count = (axis == 0) ? _mSrc->cols : _mSrc->rows;
    cmat_t* mean_matrix = malloc(count * sizeof(*mean_matrix));
    if (mean_matrix == NULL) {
        free(mean_data);
        mean_data = NULL;
        return NULL;
    }
    mean_matrix->cols = (axis == 0) ? _mSrc->cols : _mSrc->rows;
    mean_matrix->rows = 0;

    if(axis == 0){
        for(size_t col = 0; col < _mSrc->cols; ++col){
            float numerator_sum = 0.0f;
            for(size_t row = 0; row < _mSrc->rows; ++row){
                numerator_sum += _mSrc->data[row * _mSrc->cols + col];
            };
            mean_data[col] = numerator_sum / (float)_mSrc->rows;
        };
    };

    if(axis == 1){        
        for(size_t row = 0; row < _mSrc->rows; ++row){
            float numerator_sum = 0.0f;
            for(size_t col = 0; col < _mSrc->cols; ++col){
                numerator_sum += _mSrc->data[row * _mSrc->cols + col];
            };
            mean_data[row] = numerator_sum / (float)_mSrc->cols;
        };
    };

    if(mean_data){
        mean_matrix->data = mean_data;
    };

    return mean_matrix;
};

// TO FIX!
cmat_t* cmat_median(const cmat_t* _mSrc, int axis){
    if(_mSrc == NULL || _mSrc->data == NULL || axis > 1) return NULL;

    float* median_data = malloc((axis == 0 ? _mSrc->cols : (axis == 1 ? _mSrc->rows : 0)) * sizeof(*_mSrc->data));
    if(median_data == NULL) return NULL;

    size_t count = (axis == 0) ? _mSrc->cols : _mSrc->rows;
    cmat_t* median_matrix = malloc(count * sizeof(*median_matrix));
    if (median_matrix == NULL) {
        free(median_data);
        median_data = NULL;
        return NULL;
    }
    median_matrix->cols = (axis == 0) ? _mSrc->cols : _mSrc->rows;
    median_matrix->rows = 0;

    if(axis == 0){
        int num_rows = (int)_mSrc->rows;
        float *col_buf = malloc(num_rows * sizeof(*_mSrc->data));

        for(size_t col = 0; col < _mSrc->cols; ++col){
            cmat_getcol(_mSrc, col, col_buf);
            qsort(col_buf, num_rows, sizeof(*_mSrc->data), _compare_fn);
            median_data[col] = 0.5f * (col_buf[(num_rows - 1) / 2] + col_buf[num_rows / 2]);
        };

        free(col_buf);
        col_buf = NULL;
    };

    if(axis == 1){
        int num_cols = (int)_mSrc->cols;
        float *row_buf = malloc(num_cols * sizeof(*_mSrc->data));

        for(size_t row = 0; row < _mSrc->rows; ++row){
            cmat_getrow(_mSrc, row, row_buf);
            qsort(row_buf, num_cols, sizeof(*_mSrc->data), _compare_fn);
            median_data[row] = 0.5f * (row_buf[(num_cols - 1) / 2] + row_buf[num_cols / 2]);
        };

        free(row_buf);
        row_buf = NULL;
    };

    if(median_data){
        median_matrix->data = median_data;
    };

    return median_matrix;
};

// TO FIX!
cmat_t* cmat_std(const cmat_t* _mSrc, int axis){
    if(_mSrc == NULL || _mSrc->data == NULL || axis > 1) return NULL;

    float* std_data = malloc((axis == 0 ? _mSrc->cols : (axis == 1 ? _mSrc->rows : 0)) * sizeof(*_mSrc->data));
    if(std_data == NULL) return NULL;

    size_t count = (axis == 0) ? _mSrc->cols : _mSrc->rows;
    cmat_t* std_matrix = malloc(count * sizeof(*std_matrix));
    if (std_matrix == NULL) {
        free(std_data);
        std_data = NULL;
        return NULL;
    }
    std_matrix->cols = (axis == 0) ? _mSrc->cols : _mSrc->rows;
    std_matrix->rows = 0;

    if(axis == 0){
        size_t num_rows = _mSrc->rows;
        float *col_buf = malloc(num_rows * sizeof(*_mSrc->data));
        cmat_t *mean = cmat_mean(_mSrc, 0);

        for(size_t col = 0; col < _mSrc->cols; ++col){
            cmat_getcol(_mSrc, col, col_buf);

            float std_deviation_numerator = 0.0f;
            float col_mean = mean->data[col];

            for(size_t row = 0; row < num_rows; ++row){
                float diff = col_buf[row] - col_mean;
                std_deviation_numerator += diff * diff;
            }

            std_data[col] = sqrtf(std_deviation_numerator / (float)num_rows);
        };

        free(col_buf);
        col_buf = NULL;

        free(mean->data);
        mean->data = NULL;

        free(mean);
        mean = NULL;
    };

    if(std_data){
        std_matrix->data = std_data;
    };

    return std_matrix;
}

void _eval_condition_expression(
    const char* condition_syntax, 
    char* condition_expr,
    const size_t symbol_pos, 
    float* _mMaskData
){
    if(condition_syntax[symbol_pos] == '='){
            if(condition_syntax[symbol_pos - 1] == '<') {
                strncpy(condition_expr, "<=", 3);
                condition_expr[2] = '\0';
            }

            if(condition_syntax[symbol_pos - 1] == '>'){
                strncpy(condition_expr, ">=", 3);
                condition_expr[2] = '\0';
            }
        } else if (condition_syntax[symbol_pos] == '>') {
            if(condition_syntax[symbol_pos - 1] == '=') {
                char invalid_op[3] = {
                    '=', condition_syntax[symbol_pos], '\0'
                };

                char *syntax_suggestion = condition_syntax[symbol_pos] == '<' ? "<=" : ">=";
                printf("\n \n");
                fprintf(stderr,
                    "\033[31m" "[cmat] Syntax Error at position %zu:\n"
                    "  -> Invalid comparison operator '%s'\n"
                    "  -> Did you mean '%s'?\n",
                    symbol_pos,
                    invalid_op,
                    syntax_suggestion
                );
                
                free(_mMaskData);
                _mMaskData = NULL;
                return;
            };

            _mMaskData[0] = '>';
            _mMaskData[1] = '\0';
        } else if (condition_syntax[symbol_pos] == '<') {
            if(condition_syntax[symbol_pos - 1] == '=') {
                char invalid_op[3] = {
                    '=', condition_syntax[symbol_pos], '\0'
                };

                char *syntax_suggestion = condition_syntax[symbol_pos] == '<' ? "<=" : ">=";
                printf("\n \n");
                fprintf(stderr,
                    "\033[31m" "[cmat] Syntax Error at position %zu:\n"
                    "  -> Invalid comparison operator '%s'\n"
                    "  -> Did you mean '%s'?\n",
                    symbol_pos,
                    invalid_op,
                    syntax_suggestion
                );

                free(_mMaskData);
                _mMaskData = NULL;
                return;
            };

            condition_expr[0] = '<';
            condition_expr[1] = '\0';
        } else {
            free(_mMaskData);
            _mMaskData = NULL;
            return;
        };
}

void _eval_mask(
    const cmat_t* _mSrc, 
    float* _mOut, 
    const char* condition_expression, 
    const char* reading_fmt, 
    double number
){
    for(size_t n = 0; n <= 3; ++n){
        _mOut[n] = NAN;
    } // TO DO: COMPLETE ROWS AND COLS

    if(_mSrc == NULL || condition_expression == NULL || isnan(number) || reading_fmt == NULL) return;
    for(size_t row = 0; row < _mSrc->rows; ++row){
            for(size_t col = 0; col < _mSrc->cols; ++col){
                float data = _mSrc->data[row * _mSrc->cols + col];
                float evaluated_entry = !strcmp(reading_fmt, "ntm") ? (
                    !strcmp(condition_expression, ">=") ? (
                        (float)(number >= data)
                    ) : (
                        !strcmp(condition_expression, "<=") ? (
                            (float)(number <= data)
                        ) : (
                            condition_expression[0] == '>' ? (
                                (float)(number > data)
                            ) : (
                                condition_expression[0] == '<' ? (
                                    (float)(number < data)
                                ) : (
                                    0.0f
                                )
                            )
                        )
                    )
                ) : !strcmp(reading_fmt, "mtn") ? (
                    !strcmp(condition_expression, ">=") ? (
                        (float)(data >= number)
                    ) : (
                        !strcmp(condition_expression, "<=") ? (
                            (float)(data <= number)
                        ) : (
                            condition_expression[0] == '>' ? (
                                (float)(data > number)
                            ) : (
                                condition_expression[0] == '<' ? (
                                    (float)(data < number)
                                ) : (
                                    0.0f
                                )
                            )
                        )
                    )
                ) : (0.0f);
                _mOut[row * _mSrc->cols + col] = evaluated_entry;
            };
        };

    return;
};

cmat_t* cmat_mask(const cmat_t* _mSrc, const char* expr){
    if(_mSrc == NULL || expr == NULL) return NULL;
    if(strlen(expr) == 0) return NULL;

    float* mask_data = malloc(_mSrc->rows * _mSrc->cols * sizeof(*_mSrc->data));
    if(mask_data == NULL) return NULL;

    size_t condition_len = strlen(expr);
    size_t $_pos = 0;

    char condition_expression[3];
    char reading_fmt[4];

    float number_a = 0.0f;
    // float number_b = 0.0f;

    while(expr[$_pos++] != '$');
    $_pos -= 1;
    
    // $ -> First Index
    if($_pos == 0){
        size_t symbol_pos = condition_len;
        size_t first_number_pos = 0;

        while(symbol_pos-- > 0 
            && expr[symbol_pos] != '<'
            && expr[symbol_pos] != '>'
            && expr[symbol_pos] != '='
        );

        while(first_number_pos++ < condition_len && (expr[first_number_pos] < '0' || expr[first_number_pos] > '9'));

        char *number_end;
        number_a = strtof(&expr[first_number_pos], &number_end);

        strncpy(reading_fmt, "mtn", sizeof(reading_fmt));
        reading_fmt[sizeof(reading_fmt) / sizeof(char) - 1] = '\0';

        _eval_condition_expression(expr, condition_expression, symbol_pos, mask_data);
    } else if ($_pos == condition_len - 1) {
        size_t symbol_pos = condition_len;
        size_t first_number_pos = 0;

        while (symbol_pos-- > 0 
            && expr[symbol_pos] != '<' 
            && expr[symbol_pos] != '>' 
            && expr[symbol_pos] != '='
        );
        while (first_number_pos++ < condition_len && (expr[first_number_pos] < '0' || expr[first_number_pos] > '9'));

        char *number_end;
        number_a = strtof(&expr[first_number_pos], &number_end);

        strncpy(reading_fmt, "ntm", sizeof(reading_fmt));
        reading_fmt[sizeof(reading_fmt) / sizeof(char) - 1] = '\0';

        _eval_condition_expression(expr, condition_expression, symbol_pos, mask_data);
    } else {
        // $ -> Middle Index (TO DO!)
        printf("In the middle!\n");
    }

    _eval_mask(_mSrc, mask_data, condition_expression, reading_fmt, number_a);
    if (isnan(mask_data[0]) && isnan(mask_data[1]) && isnan(mask_data[2]) && isnan(mask_data[3])) {
        free(mask_data);
        mask_data = NULL;

        return NULL;
    }

    cmat_t* _mMask = malloc(sizeof(cmat_t));
    if(_mMask == NULL) {
        free(mask_data);
        return NULL;
    };
    _mMask->rows = _mSrc->rows;
    _mMask->cols = _mSrc->cols;
    _mMask->data = mask_data;

    return _mMask;
};

cmat_t* cmat_where(
    const cmat_t* _mMask, 
    const float* _mTrue, const float* _mFalse,
    float _sTrue, float _sFalse
){
    if(_mMask == NULL || _mMask->data == NULL) return NULL;
    if (_mTrue == NULL && isnan(_sTrue)) return NULL;
    if (_mFalse == NULL && isnan(_sFalse)) return NULL;

    float* data = malloc(_mMask->rows * _mMask->cols * sizeof(*_mMask->data));
    if(data == NULL) return NULL;

    for(size_t row = 0; row < _mMask->rows; ++row){
        for(size_t col = 0; col < _mMask->cols; ++col){
            data[row * _mMask->cols + col] = (int)_mMask->data[row * _mMask->cols + col] == 1 ? (
                (_mTrue != NULL) ? _mTrue[row * _mMask->cols + col] : _sTrue
            ) : (
                (_mFalse != NULL) ? _mFalse[row * _mMask->cols + col] : _sFalse
            );
        }
    };

    cmat_t* _m = malloc(sizeof(cmat_t));
    if(_m == NULL){
        free(data);
        data = NULL;

        return NULL;
    };
    _m->rows = _mMask->rows;
    _m->cols = _mMask->cols;
    _m->data = data;

    return _m;
}

cmat_t* cmat_binary_op(
    const cmat_t* _m_a, 
    const cmat_t* _m_b, 
    cmat_binary_op_t op
){
    if(_m_a == NULL || _m_b == NULL) return NULL;
    if(_m_a->rows != _m_b->rows || _m_a->cols != _m_b->cols) return NULL;
    if(_m_a->data == NULL || _m_b->data == NULL) return NULL;

    float* data_a = _m_a->data;
    float* data_b = _m_b->data;

    const size_t rows = _m_a->rows;
    const size_t cols = _m_a->cols;

    cmat_t* _m = malloc(sizeof(cmat_t));
    if(_m == NULL) return NULL;

    _m->rows = rows;
    _m->cols = cols;
    _m->data = calloc(rows * cols, sizeof(*_m_a->data));
    if(_m->data == NULL){
        free(_m);
        _m = NULL;

        return NULL;
    }

    const size_t total = rows * cols;
    switch(op){
        case CMAT_ADD:
            for(size_t i = 0; i < total; ++i) _m->data[i] = data_a[i] + data_b[i];
            break;
        case CMAT_SUB:
            for(size_t i = 0; i < total; ++i) _m->data[i] = data_a[i] - data_b[i];
            break;
        case CMAT_DIV:
            for(size_t i = 0; i < total; ++i) _m->data[i] = data_a[i] / data_b[i];
            break;
        case CMAT_MUL:
            for(size_t i = 0; i < total; ++i) _m->data[i] = data_a[i] * data_b[i];
            break;
        case CMAT_MOD:
            for(size_t i = 0; i < total; ++i) _m->data[i] = fmod(data_a[i], data_b[i]);
            break;
        case CMAT_MIN:
            for(size_t i = 0; i < total; ++i) _m->data[i] = min(data_a[i], data_b[i]);
            break;
        case CMAT_MAX:
            for(size_t i = 0; i < total; ++i) _m->data[i] = max(data_a[i], data_b[i]);
            break;
        default:
            free(_m->data);
            _m->data = NULL;

            free(_m);
            _m = NULL;

            return NULL;
    };

    return _m;
};

cmat_t* cmat_percentile(){

};

KDTree CKDTree(cmat_t* _mSrc){};