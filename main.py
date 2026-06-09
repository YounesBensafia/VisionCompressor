import sys
from PyQt6.QtWidgets import QApplication
from visioncompressor.gui.main_window import BlockMatchingGUI


def main():
    app = QApplication(sys.argv)
    gui = BlockMatchingGUI()
    gui.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
