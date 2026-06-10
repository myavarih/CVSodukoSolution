def split_cells(board):
    cells = []
    size = board.shape[0] // 9

    for r in range(9):
        for c in range(9):
            cell = board[
                r*size:(r+1)*size,
                c*size:(c+1)*size
            ]
            cells.append(cell)

    return cells