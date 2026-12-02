import random


class Player:
    """Small standard-library baseline that selects a legal move at random."""

    def _moves(self, board, attacker):
        pieces = {"A"} if attacker else {"D", "K"}
        directions = ((-1, 0), (0, -1), (1, 0), (0, 1))
        moves = []
        for row in range(9):
            for column in range(9):
                if board[row][column] not in pieces:
                    continue
                for dr, dc in directions:
                    target_row, target_column = row + dr, column + dc
                    while 0 <= target_row < 9 and 0 <= target_column < 9:
                        cell = board[target_row][target_column]
                        if cell == "X":
                            target_row += dr
                            target_column += dc
                            continue
                        if cell != ".":
                            break
                        moves.append([[row, column], [target_row, target_column]])
                        target_row += dr
                        target_column += dc
        return moves

    def play_attacker(self, board):
        moves = self._moves(board, True)
        return random.choice(moves) if moves else [[0, 3], [1, 3]]

    def play_defender(self, board):
        moves = self._moves(board, False)
        return random.choice(moves) if moves else [[4, 4], [3, 4]]
