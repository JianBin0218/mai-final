"""Change only the untimed source of host byte arrays in position_time.main."""
from worker import check_guard
check_guard()
import sys
import position_archive
import position_time


def main(model):
    records = position_archive.verify(model, cache=True)
    def archived(m, stage, bank, device):
        assert m == model and stage == 'dev'
        yield from records
    position_time.clips = archived
    position_time.main(model)


if __name__ == '__main__':
    main(sys.argv[1])
