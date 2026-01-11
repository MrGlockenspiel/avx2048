#include <immintrin.h>
#include <ncurses.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static inline __m512i grid_zero(void) {
    return _mm512_setzero_si512();
}

static inline __m512i grid_add_tile(__m512i grid) {
    __mmask16 empty_mask = _mm512_cmpeq_epi32_mask(grid, _mm512_setzero_si512());

    // count empty cells
    int count = _mm_popcnt_u32(empty_mask);
    if (count == 0) {
        return grid;
    }

    // choose random empty cell
    uint32_t r = (uint32_t) rand() % count;

    // find the r-th set bit in the mask and make new mask
    __mmask16 lane_mask = (__mmask16) _pdep_u32(1U << r, empty_mask);

    // 10% chance of 4, 90% chance of 2
    int value = (rand() % 10 == 0) ? 4 : 2;

    // blend into grid
    return _mm512_mask_blend_epi32(lane_mask, grid, _mm512_set1_epi32(value));
}

static inline __m128i compress_row_left(__m128i row) {
    // load row into array for scalar compress/merge (4 lanes)
    alignas(16) uint32_t lanes[4];
    _mm_store_si128((__m128i *) lanes, row);

    // compress non-zeros left
    uint32_t tmp[4] = {0, 0, 0, 0};
    int idx = 0;
    for (int i = 0; i < 4; i++) {
        if (lanes[i] != 0) {
            tmp[idx++] = lanes[i];
        }
    }

    // merge neighbors
    for (int i = 0; i < 3; i++) {
        if (tmp[i] != 0 && tmp[i] == tmp[i + 1]) {
            tmp[i] *= 2;
            tmp[i + 1] = 0;
        }
    }

    // compress again after merge
    uint32_t final[4] = {0, 0, 0, 0};
    idx = 0;
    for (int i = 0; i < 4; i++) {
        if (tmp[i] != 0) {
            final[idx++] = tmp[i];
        }
    }

    // load back into __m128i
    return _mm_load_si128((__m128i *) final);
}

static inline __m512i grid_move_left(__m512i grid) {
    __m512i out = grid_zero();

    __m128i row0 = _mm512_extracti32x4_epi32(grid, 0);
    row0 = compress_row_left(row0);
    out = _mm512_inserti32x4(_mm512_setzero_si512(), row0, 0);

    __m128i row1 = _mm512_extracti32x4_epi32(grid, 1);
    row1 = compress_row_left(row1);
    out = _mm512_inserti32x4(out, row1, 1);

    __m128i row2 = _mm512_extracti32x4_epi32(grid, 2);
    row2 = compress_row_left(row2);
    out = _mm512_inserti32x4(out, row2, 2);

    __m128i row3 = _mm512_extracti32x4_epi32(grid, 3);
    row3 = compress_row_left(row3);
    out = _mm512_inserti32x4(out, row3, 3);

    return out;
}

static inline __m512i grid_move_right(__m512i grid) {
    __m512i out = grid_zero();

    __m128i row0 = _mm512_extracti32x4_epi32(grid, 0);
    row0 = _mm_shuffle_epi32(row0, _MM_SHUFFLE(0, 1, 2, 3));
    row0 = compress_row_left(row0);
    row0 = _mm_shuffle_epi32(row0, _MM_SHUFFLE(0, 1, 2, 3));
    out = _mm512_inserti32x4(out, row0, 0);

    __m128i row1 = _mm512_extracti32x4_epi32(grid, 1);
    row1 = _mm_shuffle_epi32(row1, _MM_SHUFFLE(0, 1, 2, 3));
    row1 = compress_row_left(row1);
    row1 = _mm_shuffle_epi32(row1, _MM_SHUFFLE(0, 1, 2, 3));
    out = _mm512_inserti32x4(out, row1, 1);

    __m128i row2 = _mm512_extracti32x4_epi32(grid, 2);
    row2 = _mm_shuffle_epi32(row2, _MM_SHUFFLE(0, 1, 2, 3));
    row2 = compress_row_left(row2);
    row2 = _mm_shuffle_epi32(row2, _MM_SHUFFLE(0, 1, 2, 3));
    out = _mm512_inserti32x4(out, row2, 2);

    __m128i row3 = _mm512_extracti32x4_epi32(grid, 3);
    row3 = _mm_shuffle_epi32(row3, _MM_SHUFFLE(0, 1, 2, 3));
    row3 = compress_row_left(row3);
    row3 = _mm_shuffle_epi32(row3, _MM_SHUFFLE(0, 1, 2, 3));
    out = _mm512_inserti32x4(out, row3, 3);

    return out;
}

static inline __m512i grid_transpose(__m512i grid) {
    // extract rows
    __m128i r0 = _mm512_extracti32x4_epi32(grid, 0);
    __m128i r1 = _mm512_extracti32x4_epi32(grid, 1);
    __m128i r2 = _mm512_extracti32x4_epi32(grid, 2);
    __m128i r3 = _mm512_extracti32x4_epi32(grid, 3);

    // transpose 4x4 w unpack/shuffle
    __m128i t0 = _mm_unpacklo_epi32(r0, r1); // r0[0],r1[0], r0[1],r1[1]
    __m128i t1 = _mm_unpackhi_epi32(r0, r1); // r0[2],r1[2], r0[3],r1[3]
    __m128i t2 = _mm_unpacklo_epi32(r2, r3);
    __m128i t3 = _mm_unpackhi_epi32(r2, r3);

    __m128i c0 = _mm_unpacklo_epi64(t0, t2); // col 0, col 1
    __m128i c1 = _mm_unpackhi_epi64(t0, t2); // col 2, col 3
    __m128i c2 = _mm_unpacklo_epi64(t1, t3);
    __m128i c3 = _mm_unpackhi_epi64(t1, t3);

    // insert back into __m512i
    __m512i out = grid_zero();
    out = _mm512_inserti32x4(out, c0, 0);
    out = _mm512_inserti32x4(out, c1, 1);
    out = _mm512_inserti32x4(out, c2, 2);
    out = _mm512_inserti32x4(out, c3, 3);

    return out;
}

static inline __m512i grid_move_up(__m512i grid) {
    grid = grid_transpose(grid);
    grid = grid_move_left(grid);
    grid = grid_transpose(grid);
    return grid;
}

static inline __m512i grid_move_down(__m512i grid) {
    grid = grid_transpose(grid);
    grid = grid_move_right(grid);
    grid = grid_transpose(grid);
    return grid;
}

static inline void grid_print(__m512i grid, int start_y, int start_x) {
    alignas(64) uint32_t cells[16];
    _mm512_store_si512(cells, grid);

    for (int i = 0; i < 16; i++) {
        int row = i / 4;
        int col = i % 4;

        mvprintw(start_y + row, start_x + (col * 6), "%5d", cells[i]);
    }
}

static inline bool grid_check_win(__m512i grid) {
    const __m512i target = _mm512_set1_epi32(2048);
    __mmask16 win_mask = _mm512_cmpge_epi32_mask(grid, target);

    return win_mask > 0;
}

static inline bool grid_cmp(__m512i a, __m512i b) {
    return (_mm512_cmpeq_epi32_mask(a, b) == 0xFFFF);
}

int main(void) {
    srand(time(NULL));

    __m512i grid = grid_zero();
    grid = grid_add_tile(grid);
    grid = grid_add_tile(grid);

    initscr();
    cbreak();
    noecho();
    keypad(stdscr, TRUE);
    curs_set(0);

    bool running = true;

    while (running) {
        clear();
        grid_print(grid, 2, 0);

        mvprintw(0, 0, "press 'q' to quit");
        mvprintw(1, 0, "press 'r' to restart");

        if (grid_check_win(grid)) {
            mvprintw(6, 0, "you win!");
        }

        refresh();

        int ch = getch();
        __m512i old = grid;

        switch (ch) {
        case KEY_UP:
            grid = grid_move_up(grid);
            break;
        case KEY_DOWN:
            grid = grid_move_down(grid);
            break;
        case KEY_LEFT:
            grid = grid_move_left(grid);
            break;
        case KEY_RIGHT:
            grid = grid_move_right(grid);
            break;
        case 'r':
            grid = grid_zero();
            grid = grid_add_tile(grid);
            grid = grid_add_tile(grid);
            continue;
        case 'q':
            running = false;
            continue;
        default:
            continue;
        }

        // only add tile if grid changed
        if (!grid_cmp(grid, old)) {
            grid = grid_add_tile(grid);
        }
    }

    endwin();
    return 0;
}
