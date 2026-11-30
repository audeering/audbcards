import os
import pickle
import posixpath
import random

import numpy as np
import pandas as pd
import pytest

import audb
import audbackend
import audeer
import audformat
import audiofile

import audbcards


@pytest.mark.parametrize(
    "db",
    [
        "medium_db",
    ],
)
def test_dataset_property_scope(tmpdir, db, request):
    r"""Test visibility of properties in local and global scopes."""
    db = request.getfixturevalue(db)

    dataset_cache = audeer.mkdir(tmpdir, "cache")
    dataset = audbcards.Dataset(
        db.name,
        pytest.VERSION,
        cache_root=dataset_cache,
    )

    props = [x for x in dataset._cached_properties().keys()]

    # should not exist in local scope
    for prop in props:
        assert prop not in vars()

    # should not exist in global scope either
    for prop in props:
        assert prop not in globals()

    # ensure Dataset has desired attributes
    for prop in props:
        assert hasattr(dataset, prop)

    # dummy identifier must be in local scope
    repository = "foo"  # noqa F841
    assert "repository" in vars()


@pytest.mark.parametrize(
    "db, "
    "expected_description, "
    "expected_schemes_table, "
    "expected_tables_table, "
    "expected_tables_columns, "
    "expected_tables_rows, "
    "expected_segment_durations",
    [
        (
            "bare_db",
            "",
            [[]],
            [["ID", "Type", "Columns"]],
            {},
            {},
            [],
        ),
        (
            "minimal_db",
            "Minimal database.",
            [[]],
            [["ID", "Type", "Columns"], ["files", "filewise", "speaker"]],
            {"files": 1},
            {"files": 1},
            [],
        ),
        (
            "medium_db",
            "Medium database. | Some description |.",
            [
                ["ID", "Dtype", "Min", "Labels", "Mappings"],
                ["age", "int", 0, "", ""],
                ["emotion", "str", "", "angry, happy, neutral", ""],
                ["gender", "str", "", "female, male", ""],
                ["speaker", "int", "", "0, 1", "age, gender"],
            ],
            [
                ["ID", "Type", "Columns"],
                ["files", "filewise", "speaker"],
                ["segments", "segmented", "emotion"],
                ["speaker", "misc", "age, gender"],
            ],
            {"files": 1, "segments": 1, "speaker": 2},
            {"files": 2, "segments": 4, "speaker": 2},
            [0.5, 0.5, 150, 151],
        ),
        (
            "mixed_db",
            "Mixed database.",
            [
                ["ID", "Dtype"],
                ["transcription", "str"],
                ["turns", "int"],
            ],
            [
                ["ID", "Type", "Columns"],
                ["audio", "filewise", "transcription"],
                ["json", "filewise", "turns"],
            ],
            {"audio": 1, "json": 1},
            {"audio": 2, "json": 1},
            [],
        ),
    ],
)
def test_dataset(
    audb_cache,
    tmpdir,
    repository,
    request,
    db,
    expected_description,
    expected_schemes_table,
    expected_tables_table,
    expected_tables_columns,
    expected_tables_rows,
    expected_segment_durations,
):
    r"""Test audbcards.Dataset object and all its properties."""
    db = request.getfixturevalue(db)

    dataset_cache = audeer.mkdir(tmpdir, "cache")
    dataset = audbcards.Dataset(
        db.name,
        pytest.VERSION,
        cache_root=dataset_cache,
    )
    backend_interface = repository.create_backend_interface()

    # __init__
    assert dataset.name == db.name
    assert dataset.version == pytest.VERSION
    assert dataset.repository_object == repository
    with backend_interface.backend:
        # Compare only string,
        # as backends are not identical
        assert str(dataset.backend) == str(backend_interface)
    expected_header = audb.info.header(
        db.name,
        version=pytest.VERSION,
        cache_root=audb_cache,
    )
    assert str(dataset.header) == str(expected_header)
    expected_deps = audb.dependencies(
        db.name,
        version=pytest.VERSION,
        cache_root=audb_cache,
    )
    expected_df = expected_deps()
    pd.testing.assert_frame_equal(dataset.deps(), expected_df)

    # archives
    expected_archives = len(expected_df.loc[expected_deps.media].archive.unique())
    assert dataset.archives == expected_archives

    # bit depths
    expected_bit_depths = sorted(
        list(
            set(
                bit_depth
                for file in expected_deps.media
                if (bit_depth := expected_deps.bit_depth(file))
            )
        )
    )
    assert dataset.bit_depths == expected_bit_depths

    # channels
    expected_channels = sorted(
        list(
            set(
                channel
                for file in expected_deps.media
                if (channel := expected_deps.channels(file))
            )
        )
    )
    assert dataset.channels == expected_channels

    # files
    expected_files = len(db.files)
    assert dataset.files == expected_files

    # file_duration_histogram
    expected_file_durations = [
        dur for file in expected_deps.media if (dur := expected_deps.duration(file))
    ]
    assert all([d > 0 for d in expected_file_durations])
    histogram = dataset.file_duration_histogram
    assert histogram["counts"].sum() == len(expected_file_durations)
    if len(expected_file_durations) > 0:
        assert histogram["min"] == min(expected_file_durations)
        assert histogram["max"] == max(expected_file_durations)
    else:
        assert histogram["min"] == histogram["max"] == 0

    # duration
    expected_duration = sum(expected_file_durations)
    assert dataset.duration == pd.to_timedelta(expected_duration, unit="s")

    # formats
    expected_formats = sorted(
        list(set(audeer.file_extension(file) for file in db.files))
    )
    assert dataset.formats == expected_formats

    # license
    expected_license = db.license or "Unknown"
    assert dataset.license == expected_license

    # license link
    if db.license_url is None or len(db.license_url) == 0:
        expected_license_link = None
    else:
        expected_license_link = db.license_url
    assert dataset.license_link == expected_license_link

    with backend_interface.backend:
        # publication_date:
        expected_publication_date = backend_interface.date(
            backend_interface.join("/", db.name, "db.yaml"),
            pytest.VERSION,
        )
        assert dataset.publication_date == expected_publication_date

        # publication_owner
        expected_publication_owner = backend_interface.owner(
            backend_interface.join("/", db.name, "db.yaml"),
            pytest.VERSION,
        )
        assert dataset.publication_owner == expected_publication_owner

    # repository
    assert dataset.repository == repository.name

    # sampling_rates
    expected_sampling_rates = sorted(
        list(
            set(
                sr
                for file in expected_deps.media
                if (sr := expected_deps.sampling_rate(file))
            )
        )
    )
    assert dataset.sampling_rates == expected_sampling_rates

    # schemes
    expected_schemes = list(db.schemes)
    assert dataset.schemes == expected_schemes

    # schemes_table
    assert dataset.schemes_table == expected_schemes_table

    # segment_duration_histogram
    histogram = dataset.segment_duration_histogram
    assert histogram["counts"].sum() == len(expected_segment_durations)
    if len(expected_segment_durations) > 0:
        assert histogram["min"] == min(expected_segment_durations)
        assert histogram["max"] == max(expected_segment_durations)
        expected_counts, expected_bin_edges = np.histogram(
            expected_segment_durations,
            bins=1000,
        )
        np.testing.assert_equal(histogram["counts"], expected_counts)
        np.testing.assert_allclose(histogram["bin_edges"], expected_bin_edges)
    else:
        assert histogram["min"] == histogram["max"] == 0

    # segments
    expected_segments = str(len(db.segments))
    assert dataset.segments == expected_segments

    # short_description
    assert dataset.short_description == expected_description

    # tables
    expected_tables = list(db)
    assert dataset.tables == expected_tables

    # tables_columns
    assert dataset.tables_columns == expected_tables_columns

    # tables_rows
    assert dataset.tables_rows == expected_tables_rows

    # tables_table
    assert dataset.tables_table == expected_tables_table

    # version
    expected_version = pytest.VERSION
    assert dataset.version == expected_version


@pytest.mark.parametrize(
    "languages, iso_languages_expected",
    [
        (["greek", "Greek", "gr"], ["greek", "Greek", "gr"]),
        (["en", "English", "english", "En"], ["eng"]),
        (["de", "German", "german", "deu"], ["deu"]),
        (
            [
                "Algerian Arabic",
                "Egyptian Arabic",
                "Libyan Arabic",
                "Moroccan Arabic",
                "Levantine Arabic",
            ],
            ["arq", "arz", "ayl", "ary", "apc"],
        ),
        (["Algerian Arabic"], ["arq"]),
        (["Egyptian Arabic"], ["arz"]),
        (["Libyan Arabic"], ["ayl"]),
        (["Moroccan Arabic"], ["ary"]),
        (["Levantine Arabic"], ["apc"]),
    ],
)
def test_iso_language_mappings(languages, iso_languages_expected):
    """Test ISO 639-3 language mapping method."""
    iso_languages_calculated = audbcards.Dataset._map_iso_languages(languages)
    assert iso_languages_calculated == sorted(iso_languages_expected)


@pytest.mark.parametrize(
    "dbs",
    [
        ["minimal_db", "medium_db"],
    ],
)
def test_iso_language_property(dbs, cache, request):
    """Test ISO 639-3 language mapping property."""
    dbs = [request.getfixturevalue(db) for db in dbs]

    datasets = [
        audbcards.Dataset(db.name, pytest.VERSION, cache_root=cache) for db in dbs
    ]
    _ = [dataset.iso_languages for dataset in datasets]


@pytest.mark.parametrize(
    "db",
    [
        "medium_db",
    ],
)
def test_dataset_example_media(db, cache, request):
    r"""Test Dataset.example_media.

    It checks that the desired audio file
    is selected as example.

    """
    db = request.getfixturevalue(db)
    dataset = audbcards.Dataset(db.name, pytest.VERSION, cache_root=cache)

    # Relative path to audio file from database
    # as written in the dependencies table,
    # for example data/file.wav
    durations = [d.total_seconds() for d in db.files_duration(db.files)]
    median_duration = np.median([d for d in durations if 0.5 < d < 300])
    expected_example_index = min(
        range(len(durations)), key=lambda n: abs(durations[n] - median_duration)
    )
    expected_example = audeer.path(db.files[expected_example_index]).replace(
        os.sep, posixpath.sep
    )
    expected_example = "/".join(expected_example.split("/")[-2:])
    assert dataset.example_media == expected_example


def test_dataset_example_media_mixed(cache, mixed_media_db):
    r"""Test Dataset.example_media with mixed WAV and JSON files.

    The database has deps.media ordered as:
        a0.json (0s), b0.wav (1s), b1.wav (2s), b2.wav (3s)

    The median of valid durations [1, 2, 3] is 2,
    so example_media should return b1.wav.
    A buggy implementation that indexes deps.media
    with an index from the filtered durations list
    would return b0.wav (off by one due to the skipped JSON).

    """
    dataset = audbcards.Dataset(mixed_media_db.name, pytest.VERSION, cache_root=cache)
    assert dataset.example_media == "b1.wav"


@pytest.mark.parametrize(
    "db, expected",
    [
        ("mixed_db", "c0.json"),
        ("medium_db", None),
        ("attachment_db", None),
        ("mixed_attachment_db", "c0.json"),
    ],
)
def test_dataset_example_json(db, expected, cache, request):
    r"""Test Dataset.example_json.

    It checks that the desired json file
    is selected as example.

    """
    db = request.getfixturevalue(db)
    dataset = audbcards.Dataset(db.name, pytest.VERSION, cache_root=cache)
    assert dataset.example_json == expected


@pytest.mark.parametrize(
    "files_in_archive, expected",
    [
        (1000, "c0.json"),
        (1001, None),
    ],
)
def test_dataset_example_json_archive_limit(
    cache, mixed_db, monkeypatch, files_in_archive, expected
):
    r"""Test archive size limit of Dataset.example_json.

    A json file is only selected as example
    if it is stored in an archive
    with at most 1000 files.

    """
    monkeypatch.setattr(
        audbcards.core.dataset._Dataset,
        "_files_in_archive",
        lambda self, file: files_in_archive,
    )
    dataset = audbcards.Dataset(mixed_db.name, pytest.VERSION, cache_root=cache)
    assert dataset.example_json == expected


@pytest.mark.parametrize(
    "files_in_archive, expected_example",
    [
        (99, True),
        (100, False),
    ],
)
def test_dataset_example_media_archive_limit(
    cache, medium_db, monkeypatch, files_in_archive, expected_example
):
    r"""Test archive size limit of Dataset.example_media.

    A media file is only selected as example
    if it is stored in an archive
    with less than 100 files.

    """
    monkeypatch.setattr(
        audbcards.core.dataset._Dataset,
        "_files_in_archive",
        lambda self, file: files_in_archive,
    )
    dataset = audbcards.Dataset(medium_db.name, pytest.VERSION, cache_root=cache)
    assert (dataset.example_media is not None) == expected_example


@pytest.fixture
def constructor(tmpdir, medium_db, request):
    """Fixture to test Dataset constructor."""
    db = medium_db
    dataset_cache = audeer.mkdir(tmpdir, "cache")
    dataset_cache_filename = audbcards.Dataset._dataset_cache_path(
        db.name, pytest.VERSION, dataset_cache
    )

    ex0 = os.path.exists(dataset_cache_filename)

    ds_uncached = audbcards.Dataset(db.name, pytest.VERSION, cache_root=dataset_cache)

    ex1 = os.path.exists(dataset_cache_filename)

    ds_cached = audbcards.Dataset(db.name, pytest.VERSION, cache_root=dataset_cache)

    ex2 = os.path.exists(dataset_cache_filename)

    constructor = (ds_uncached, ds_cached, [ex0, ex1, ex2])

    return constructor


@pytest.mark.usefixtures("constructor")
class TestConstructor(object):
    """Test constructor class method.

    Testing of

    - existence of cache files
    - equality of property lists

    Currently the property values are not tested.
    Differences are unlikely.

    """

    def test_cache_file_existence(self, constructor):
        """Test that cache file comes into existence properly."""
        _, _, cache_file_existence = constructor
        expected_cache_file_existence = [False, True, True]
        assert cache_file_existence == expected_cache_file_existence

    def test_props_equal(self, constructor):
        """Cached and uncached datasets have equal props."""
        ds_uncached, ds_cached, _ = constructor
        props_uncached = ds_uncached._cached_properties()
        props_cached = ds_cached._cached_properties()
        list_props_uncached = list(props_uncached.keys())
        list_props_cached = list(props_cached.keys())
        assert list_props_uncached == list_props_cached


@pytest.mark.parametrize(
    "db",
    [
        "medium_db",
    ],
)
def test_dataset_cache_root(tmpdir, request, db):
    """Test configuration of cache root.

    ``cache_root`` can be provided by different options,
    in the following precedence:

    * as argument to ``audbcards.Dataset()``
    * as environment variable ``AUDBCARDS_CACHE_ROOT``
    * as ``audbcards.config.CACHE_ROOT`` entry

    """
    db = request.getfixturevalue(db)
    cache_root1 = audeer.mkdir(tmpdir, "cache1")
    cache_root2 = audeer.mkdir(tmpdir, "cache2")
    cache_root3 = audeer.mkdir(tmpdir, "cache3")
    assert audbcards.config.CACHE_ROOT == "~/.cache/audbcards"
    audbcards.config.CACHE_ROOT = cache_root1
    dataset = audbcards.Dataset(db.name, pytest.VERSION)
    assert dataset.cache_root == cache_root1
    os.environ["AUDBCARDS_CACHE_ROOT"] = cache_root2
    dataset = audbcards.Dataset(db.name, pytest.VERSION)
    assert dataset.cache_root == cache_root2
    dataset = audbcards.Dataset(
        db.name,
        pytest.VERSION,
        cache_root=cache_root3,
    )
    assert dataset.cache_root == cache_root3


def test_dataset_cache_path():
    """Test Value of default cache path."""
    cache_path_calculated = audbcards.core.dataset._Dataset._dataset_cache_path(
        "emodb",
        "1.2.1",
        "~/.cache/audbcards",
    )

    cache_path_expected = audeer.path(
        os.path.expanduser("~"),
        ".cache",
        "audbcards",
        "emodb",
        "1.2.1",
        "emodb-1.2.1.pkl",
    )
    assert cache_path_calculated == cache_path_expected


@pytest.mark.parametrize(
    "db",
    [
        "medium_db",
    ],
)
def test_dataset_cache_loading(audb_cache, tmpdir, repository, db, request):
    """Test cached properties after loading from cache.

    We no longer store all attributes/properties
    in cache as pickle files,
    but limit ourselves to the cached properties.
    This test ensures,
    that other attributes will be re-calculated.

    """
    db = request.getfixturevalue(db)
    cache_root = audeer.mkdir(tmpdir, "cache")
    dataset = audbcards.Dataset(db.name, pytest.VERSION, cache_root=cache_root)
    del dataset
    dataset = audbcards.Dataset(db.name, pytest.VERSION, cache_root=cache_root)
    deps = audb.dependencies(
        db.name,
        version=pytest.VERSION,
        cache_root=audb_cache,
    )
    backend_interface = repository.create_backend_interface()
    with backend_interface.backend:
        header = audb.info.header(
            db.name,
            version=pytest.VERSION,
            load_tables=True,
            cache_root=audb_cache,
        )
        # Compare only string representation,
        # as objects are not identical
        assert str(dataset.backend) == str(backend_interface)
        assert dataset.deps == deps
        # The dataset header is a not fully loaded `audformat.Database` object,
        # so we cannot directly use `audformat.Database.__eq__()`
        # to compare it.
        assert str(dataset.header) == str(header)
        assert dataset.repository_object == repository


@pytest.mark.parametrize("load_tables_first", [True, False])
def test_dataset_cache_content(tmpdir, monkeypatch, medium_db, load_tables_first):
    """Test content of cache file and memory release.

    The cache file should only store public cached properties,
    also when it is stored again
    to add table related cached properties,
    or when it contains private attributes,
    as written by older versions of audbcards.
    After creating or loading a dataset,
    its private attributes should be released.

    Args:
        tmpdir: tmpdir fixture
        monkeypatch: monkeypatch fixture
        medium_db: medium_db fixture
        load_tables_first: if ``True``,
            the dataset is first created
            with ``load_tables=True``

    """
    dataset_cls = audbcards.core.dataset._Dataset
    cache_root = audeer.mkdir(tmpdir, "cache")
    cache_file = dataset_cls._dataset_cache_path(
        medium_db.name,
        pytest.VERSION,
        cache_root,
    )
    public_cached_properties = dataset_cls._cached_property_names(private=False)
    private_attributes = ["_backend", "_deps", "_header", "_segments"]

    def load_dataset(load_tables=True):
        return audbcards.Dataset(
            medium_db.name,
            pytest.VERSION,
            cache_root=cache_root,
            load_tables=load_tables,
        )

    def cache_file_content() -> dict:
        with open(cache_file, "rb") as fp:
            return pickle.load(fp).__dict__

    def assert_clean(dataset):
        content = cache_file_content()
        assert len(content) > 0
        stored_attributes = public_cached_properties + ["_cached_repository"]
        assert all(name in stored_attributes for name in content)
        for name in private_attributes:
            assert name not in dataset.__dict__

    # Create dataset and cache file
    dataset = load_dataset(load_tables_first)
    assert_clean(dataset)

    # Load from cache,
    # which adds table related properties
    # if created with load_tables=False
    dataset = load_dataset()
    assert_clean(dataset)

    # Private attributes are loaded again when needed
    assert dataset.header.name == medium_db.name
    assert len(dataset.deps.media) > 0
    assert dataset._segments.num_rows > 0

    # Simulate cache file written by older versions of audbcards,
    # which stored all attributes
    # and obsolete properties like file durations
    obsolete_attributes = ["file_durations", "segment_durations"]
    for name in obsolete_attributes:
        dataset.__dict__[name] = [1.0, 2.0]
    with monkeypatch.context() as m:
        m.setattr(dataset_cls, "__getstate__", lambda self: self.__dict__)
        dataset_cls._save_pickled(dataset, cache_file)
    assert "_header" in cache_file_content()
    assert "file_durations" in cache_file_content()
    dataset = load_dataset()
    assert_clean(dataset)
    for name in obsolete_attributes:
        assert name not in dataset.__dict__

    # Release public cached properties on request
    assert "segment_duration_histogram" in dataset.__dict__
    dataset._release_memory(cached_properties=["segment_duration_histogram"])
    assert "segment_duration_histogram" not in dataset.__dict__


def test_dataset_repository_after_release(tmpdir, monkeypatch, repository, medium_db):
    """Test repository and backend after releasing memory.

    A newly created dataset should keep its repository object,
    so that the backend is loaded again
    from the same repository,
    even if the repository configuration changes.

    Args:
        tmpdir: tmpdir fixture
        monkeypatch: monkeypatch fixture
        repository: repository fixture
        medium_db: medium_db fixture

    """
    cache_root = audeer.mkdir(tmpdir, "cache")
    dataset = audbcards.Dataset(
        medium_db.name,
        pytest.VERSION,
        cache_root=cache_root,
    )
    assert "_backend" not in dataset.__dict__
    assert dataset.__dict__["_repository_object"] == repository

    # Change repository configuration
    other_repository = audb.Repository(
        name="data-other",
        host=audeer.mkdir(tmpdir, "other-repo"),
        backend="file-system",
    )
    monkeypatch.setattr(audb.config, "REPOSITORIES", [other_repository])

    assert dataset.repository_object == repository
    backend_interface = dataset.backend
    with backend_interface.backend:
        assert backend_interface.exists(f"/{medium_db.name}/db.yaml", pytest.VERSION)


def test_dataset_cache_root_loaded(tmpdir, medium_db):
    """Test cache root of dataset loaded from cache.

    The cache root is not stored in the cache file,
    but has to be available
    when the dataset is loaded from cache.
    Loading from cache should not rewrite the cache file.

    Args:
        tmpdir: tmpdir fixture
        medium_db: medium_db fixture

    """
    cache_root = audeer.mkdir(tmpdir, "cache")
    cache_file = audbcards.core.dataset._Dataset._dataset_cache_path(
        medium_db.name,
        pytest.VERSION,
        cache_root,
    )

    def load_dataset():
        return audbcards.Dataset(
            medium_db.name,
            pytest.VERSION,
            cache_root=cache_root,
        )

    # Create dataset and cache file
    dataset = load_dataset()
    assert dataset.cache_root == cache_root
    mtime = os.path.getmtime(cache_file)

    # Load from cache
    dataset = load_dataset()
    assert dataset.cache_root == cache_root
    assert os.path.getmtime(cache_file) == mtime


def test_dataset_save_pickled_atomic(tmpdir, monkeypatch):
    """Test cache file is not corrupted by interrupted write.

    If writing the cache file fails,
    an existing cache file should stay unchanged,
    and no temporary file should be left behind.

    Args:
        tmpdir: tmpdir fixture
        monkeypatch: monkeypatch fixture

    """
    save_pickled = audbcards.core.dataset._Dataset._save_pickled
    cache_dir = audeer.mkdir(tmpdir, "cache")
    cache_file = audeer.path(cache_dir, "db.pkl")

    # Write valid cache file
    save_pickled({"a": 1}, cache_file)
    with open(cache_file, "rb") as fp:
        assert pickle.load(fp) == {"a": 1}

    # Simulate interrupted write,
    # that has already written part of the pickle
    def interrupted_dump(obj, f, protocol=None):
        f.write(b"\x80\x04incomplete")
        raise KeyboardInterrupt()

    with monkeypatch.context() as m:
        m.setattr(pickle, "dump", interrupted_dump)
        with pytest.raises(KeyboardInterrupt):
            save_pickled({"a": 2}, cache_file)

    # Existing cache file is unchanged
    with open(cache_file, "rb") as fp:
        assert pickle.load(fp) == {"a": 1}
    # No temporary files are left
    assert audeer.list_file_names(cache_dir, basenames=True) == ["db.pkl"]

    # Overwrite cache file
    save_pickled({"a": 3}, cache_file)
    with open(cache_file, "rb") as fp:
        assert pickle.load(fp) == {"a": 3}
    assert audeer.list_file_names(cache_dir, basenames=True) == ["db.pkl"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("abc\ndef", "abc\\ndef"),
        ("a" * 101, "a" * 97 + "..."),
        ('<a href="http://www.google.de">text link</a>', "text link"),
        (None, ""),
        (pd.NA, ""),
    ],
)
def test_dataset_parse_text(text, expected):
    """Test parsing of text."""
    assert audbcards.Dataset._parse_text(text) == expected


def test_dataset_scheme_summary(tmpdir, repository, audb_cache):
    """Test scheme_summary attribute."""
    # Create dataset using speaker scheme labels
    # (https://github.com/audeering/audbcards/issues/118)
    name = "db"
    db_path = audeer.mkdir(audeer.path(tmpdir, name))
    db = audformat.Database(name=name)
    db.schemes["speaker"] = audformat.Scheme("str", labels=["s0", "s1"])
    db.save(db_path)

    # Publish and load database
    version = "1.0.0"
    audb.publish(db_path, version, repository)

    ds = audbcards.Dataset(name, version)
    assert ds.schemes_summary == "speaker"


@pytest.mark.parametrize(
    "storage_format, random_access",
    [
        (audformat.define.TableStorageFormat.CSV, True),
        (audformat.define.TableStorageFormat.PARQUET, True),
        (audformat.define.TableStorageFormat.PARQUET, False),
    ],
)
def test_dataset_tables_stats(
    tmpdir,
    monkeypatch,
    repository,
    storage_format,
    random_access,
):
    r"""Test table statistics and preview.

    Tables stored as PARQUET files
    are not loaded completely into memory
    to gather the number of rows
    and the table preview.
    This test ensures that the results
    are identical to loading the complete tables.

    If ``random_access`` is ``False``,
    the backend is treated as not supporting
    random access to files,
    and PARQUET tables are downloaded to the audb cache.

    """
    if not random_access:

        def open_file(*args, **kwargs):
            raise audbackend.BackendError(NotImplementedError())

        monkeypatch.setattr(audbackend.interface.Versioned, "open_file", open_file)
    name = f"tables-stats-{storage_format}-{random_access}"
    db_path = audeer.mkdir(tmpdir, name)
    db = audformat.Database(name=name)

    # Misc table, used as scheme labels,
    # with more rows than shown in the preview,
    # and an ID sorted before the table using it
    speakers = [f"s{n}" for n in range(8)]
    db.schemes["age"] = audformat.Scheme("int", minimum=0)
    db["actors"] = audformat.MiscTable(
        pd.Index(speakers, dtype="string", name="speaker")
    )
    db["actors"]["age"] = audformat.Column(scheme_id="age")
    db["actors"]["age"].set([20 + n for n in range(8)])
    db.schemes["speaker"] = audformat.Scheme("str", labels="actors")

    # Filewise table with more rows than shown in the preview,
    # containing in its preview speakers
    # not contained in the preview of the misc table
    files = [f"f{n:02d}.wav" for n in range(12)]
    db["files"] = audformat.Table(audformat.filewise_index(files))
    db["files"]["speaker"] = audformat.Column(scheme_id="speaker")
    db["files"]["speaker"].set([speakers[7 - n % 8] for n in range(12)])
    db["files"]["text"] = audformat.Column()
    db["files"]["text"].set([f"text {n}" for n in range(12)])

    # Segmented table
    db["segments"] = audformat.Table(
        audformat.segmented_index(
            files=files[:6],
            starts=[0, 0.1, 0.2, 0, 0.1, 0.2],
            ends=[0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
        )
    )
    db["segments"]["value"] = audformat.Column()
    db["segments"]["value"].set([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

    # Second segmented table,
    # sharing segments with the first one,
    # and containing a segment without end
    db["segments2"] = audformat.Table(
        audformat.segmented_index(
            files=[files[7], files[0], files[8]],
            starts=[0.5, 0, 0.1],
            ends=[0.6, 0.1, pd.NaT],
        )
    )
    db["segments2"]["value"] = audformat.Column()
    db["segments2"]["value"].set([0.7, 0.8, 0.9])

    # Empty table
    db["empty"] = audformat.Table(audformat.filewise_index())
    db["empty"]["value"] = audformat.Column()

    for file in files:
        signal = np.zeros((1, 2000))
        audiofile.write(audeer.path(db_path, file), signal, 8000)
    db.save(db_path, storage_format=storage_format)
    audb.publish(db_path, pytest.VERSION, repository)

    with monkeypatch.context() as m:
        if storage_format == audformat.define.TableStorageFormat.PARQUET:
            # Ensure PARQUET tables are not loaded completely
            def load_table(*args, **kwargs):
                raise AssertionError("PARQUET table was loaded completely")

            m.setattr(audb, "load_table", load_table)
        ds = audbcards.Dataset(
            name,
            pytest.VERSION,
            cache_root=audeer.mkdir(tmpdir, "cache"),
        )
    for table in ["actors", "files", "segments", "segments2", "empty"]:
        df = audb.load_table(name, table, version=pytest.VERSION, verbose=False)
        stats = ds._tables_stats[table]
        assert stats["rows"] == len(df)
        assert stats["columns"] == len(df.columns)
        pd.testing.assert_frame_equal(stats["preview"], df.head(5))
    assert ds.tables_rows == {
        "actors": 8,
        "files": 12,
        "segments": 6,
        "segments2": 3,
        "empty": 0,
    }

    # Segments are identical to union of complete segmented tables
    index = audformat.utils.union(
        [
            audb.load_table(name, table, version=pytest.VERSION, verbose=False).index
            for table in ["segments", "segments2"]
        ]
    )
    expected_durations = [
        (end - start).total_seconds()
        for start, end in zip(
            index.get_level_values("start"),
            index.get_level_values("end"),
        )
    ]
    assert ds.segments == str(len(index)) == "8"
    np.testing.assert_equal(ds._segment_durations(), expected_durations)
    assert np.isnan(ds._segment_durations()[-1])
    # Segments without end are ignored in histogram
    histogram = ds.segment_duration_histogram
    assert histogram["counts"].sum() == len(expected_durations) - 1
    assert histogram["min"] == np.nanmin(expected_durations)
    assert histogram["max"] == np.nanmax(expected_durations)

    # Header still holds complete misc table
    assert list(ds.header["actors"].index) == speakers


class TestDatasetLoadTables:
    r"""Test load_tables argument of audbcards.Dataset."""

    @pytest.fixture(autouse=True)
    def prepare(self, cache, medium_db):
        r"""Provide test class with cache, database name and database version.

        Args:
            cache: cache fixture
            medium_db: medium_db fixture

        """
        self.name = medium_db.name
        self.version = pytest.VERSION
        self.cache_root = cache

    def assert_has_table_properties(self, expected: bool):
        r"""Assert dataset holds table related cached properties.

        Args:
            expected: if ``True``,
                ``dataset`` is expected to contain table related properties

        """
        table_related_properties = [
            "segment_duration_histogram",
            "segments",
        ]
        for table_related_property in table_related_properties:
            if expected:
                assert table_related_property in self.dataset.__dict__
            else:
                assert table_related_property not in self.dataset.__dict__

    def load_dataset(self, *, load_tables: bool):
        r"""Load dataset.

        Call ``audbcards.Dataset`` and assign result to ``self.dataset``.

        Args:
            load_tables: if ``True``,
                it caches properties,
                that need to load filewise/segmented tables

        """
        self.dataset = audbcards.Dataset(
            self.name,
            self.version,
            cache_root=self.cache_root,
            load_tables=load_tables,
        )

    @pytest.mark.parametrize("load_tables_first", [True, False])
    def test_load_tables(self, load_tables_first):
        r"""Load dataset with/without table related properties.

        This tests if the table related arguments
        are stored or omitted in cache,
        dependent on the ``load_tables`` argument.

        It also loads the dataset another two times from cache,
        with changing ``load_tables``
        arguments,
        which should always result
        in existing table related properties,
        as a cache stored first with ``load_tables=False``,
        should be updated when loading again with ``load_tables=True``.

        Args:
            load_tables_first: if ``True``,
                it calls ``audbcards.Dataset``
                with ``load_tables=True``
                during it first call

        """
        self.load_dataset(load_tables=load_tables_first)
        self.assert_has_table_properties(load_tables_first)
        self.load_dataset(load_tables=not load_tables_first)
        self.assert_has_table_properties(True)
        self.load_dataset(load_tables=load_tables_first)
        self.assert_has_table_properties(True)


def test_dataset_repository_not_cached(tmpdir, monkeypatch, repository, medium_db):
    """Test repository is not read from cache.

    The cache file should not store the repository,
    as a dataset might be moved to another repository
    after it was cached.
    An outdated repository stored in a cache file
    by older versions of audbcards
    should be replaced,
    and removed from the cache file.

    Args:
        tmpdir: tmpdir fixture
        monkeypatch: monkeypatch fixture
        repository: repository fixture
        medium_db: medium_db fixture

    """
    dataset_cls = audbcards.core.dataset._Dataset
    cache_root = audeer.mkdir(tmpdir, "cache")
    cache_file = dataset_cls._dataset_cache_path(
        medium_db.name,
        pytest.VERSION,
        cache_root,
    )

    def load_dataset():
        return audbcards.Dataset(medium_db.name, pytest.VERSION, cache_root=cache_root)

    def cache_file_content() -> dict:
        with open(cache_file, "rb") as fp:
            return pickle.load(fp).__dict__

    # Create dataset and cache file
    dataset = load_dataset()
    assert dataset.repository == repository.name
    for name in dataset_cls._uncached_properties:
        assert name not in cache_file_content()

    # Simulate cache file written by older versions of audbcards,
    # which stored an outdated repository
    dataset.__dict__["repository"] = "outdated"
    # Obsolete property of older versions
    dataset.__dict__["repository_link"] = "outdated-link"
    with monkeypatch.context() as m:
        m.setattr(dataset_cls, "__getstate__", lambda self: self.__dict__)
        dataset_cls._save_pickled(dataset, cache_file)
    assert cache_file_content()["repository"] == "outdated"

    dataset = load_dataset()
    assert dataset.repository == repository.name
    assert "repository_link" not in dataset.__dict__
    for name in dataset_cls._uncached_properties + ["repository_link"]:
        assert name not in cache_file_content()


@pytest.mark.parametrize("load_tables", [True, False])
def test_dataset_missing_cached_properties(tmpdir, monkeypatch, json_db, load_tables):
    """Test cached properties missing in cache file are added.

    Cache files written by older versions of audbcards
    might not contain cached properties
    added in newer versions.
    Those properties should be calculated
    when loading the dataset from cache,
    and stored in the cache file,
    to not calculate them again
    every time the dataset is loaded.
    Table related cached properties
    should only be added,
    if ``load_tables`` is ``True``.

    Args:
        tmpdir: tmpdir fixture
        monkeypatch: monkeypatch fixture
        json_db: json_db fixture
        load_tables: if tables should be loaded

    """
    dataset_cls = audbcards.core.dataset._Dataset
    cache_root = audeer.mkdir(tmpdir, "cache")
    cache_file = dataset_cls._dataset_cache_path(
        json_db.name,
        pytest.VERSION,
        cache_root,
    )
    table_property = "tables_preview"
    assert table_property in dataset_cls._table_related_cached_properties
    missing_properties = ["file_duration_histogram", "example_json", table_property]
    if load_tables:
        refilled_properties = missing_properties
    else:
        refilled_properties = [p for p in missing_properties if p != table_property]

    def load_dataset(load_tables: bool):
        # Reset random generator used by `example_json`,
        # to ensure the same file is selected every time
        monkeypatch.setattr(audbcards.core.dataset, "rng", random.Random(123))
        return audbcards.Dataset(
            json_db.name,
            pytest.VERSION,
            cache_root=cache_root,
            load_tables=load_tables,
        )

    def cache_file_content() -> dict:
        with open(cache_file, "rb") as fp:
            return pickle.load(fp).__dict__

    # Create dataset and cache file,
    # including table related properties
    dataset = load_dataset(load_tables=True)
    expected = {name: cache_file_content()[name] for name in missing_properties}
    assert expected["example_json"] is not None

    # Simulate cache file written by older versions of audbcards,
    # which did not contain some of the cached properties
    content = cache_file_content()
    for name in missing_properties:
        content.pop(name)
    dataset.__dict__ = content
    dataset_cls._save_pickled(dataset, cache_file)
    for name in missing_properties:
        assert name not in cache_file_content()

    # Missing properties are added when loading from cache,
    # table related properties only if requested
    dataset = load_dataset(load_tables)
    for name in refilled_properties:
        assert name in dataset.__dict__
        np.testing.assert_equal(cache_file_content()[name], expected[name])
    for name in set(missing_properties) - set(refilled_properties):
        assert name not in dataset.__dict__
        assert name not in cache_file_content()

    # Loading again does not write the cache file again
    def fail_save_pickled(obj, path):
        raise AssertionError("cache file should not be written again")

    with monkeypatch.context() as m:
        m.setattr(dataset_cls, "_save_pickled", staticmethod(fail_save_pickled))
        load_dataset(load_tables)


def test_dataset_cached_example_json_attachment(tmpdir, attachment_db):
    """Test cached attachment as example json is replaced.

    Cache files written by older versions of audbcards
    might store an attachment as example json,
    which cannot be loaded as media.
    It should be calculated again
    when loading the dataset from cache,
    and stored in the cache file.

    Args:
        tmpdir: tmpdir fixture
        attachment_db: attachment_db fixture

    """
    dataset_cls = audbcards.core.dataset._Dataset
    cache_root = audeer.mkdir(tmpdir, "cache")
    cache_file = dataset_cls._dataset_cache_path(
        attachment_db.name,
        pytest.VERSION,
        cache_root,
    )

    def cache_file_content() -> dict:
        with open(cache_file, "rb") as fp:
            return pickle.load(fp).__dict__

    # Create dataset and cache file
    dataset = audbcards.Dataset(
        attachment_db.name, pytest.VERSION, cache_root=cache_root
    )
    assert dataset.example_json is None

    # Simulate cache file written by older versions of audbcards,
    # which stored the attachment as example json
    content = cache_file_content()
    content["example_json"] = "manifest.json"
    dataset.__dict__ = content
    dataset_cls._save_pickled(dataset, cache_file)
    assert cache_file_content()["example_json"] == "manifest.json"

    # Example json is calculated again when loading from cache
    dataset = audbcards.Dataset(
        attachment_db.name, pytest.VERSION, cache_root=cache_root
    )
    assert dataset.example_json is None
    assert cache_file_content()["example_json"] is None


def test_dataset_publication_after_move(tmpdir, monkeypatch, repository, medium_db):
    """Test publication details of a moved dataset.

    Publication date and owner are stored in the cache file,
    together with the repository they were requested from.
    They should only be requested again,
    if the repository of the dataset has changed,
    or the cache file does not store the repository,
    as written by older versions of audbcards.

    Args:
        tmpdir: tmpdir fixture
        monkeypatch: monkeypatch fixture
        repository: repository fixture
        medium_db: medium_db fixture

    """
    dataset_cls = audbcards.core.dataset._Dataset
    cache_root = audeer.mkdir(tmpdir, "cache")
    cache_file = dataset_cls._dataset_cache_path(
        medium_db.name,
        pytest.VERSION,
        cache_root,
    )
    repository_key = dataset_cls._repository_key(repository)

    def load_dataset():
        return audbcards.Dataset(
            medium_db.name,
            pytest.VERSION,
            cache_root=cache_root,
            repository=repository,
        )

    def cache_file_content() -> dict:
        with open(cache_file, "rb") as fp:
            return pickle.load(fp).__dict__

    def store_cache_file(dataset, cached_repository):
        dataset.__dict__["publication_date"] = "outdated-date"
        dataset.__dict__["publication_owner"] = "outdated-owner"
        if cached_repository is None:
            dataset.__dict__.pop("_cached_repository", None)
        else:
            dataset.__dict__["_cached_repository"] = cached_repository
        dataset_cls._save_pickled(dataset, cache_file)

    # Create dataset and cache file
    dataset = load_dataset()
    publication_date = dataset.publication_date
    publication_owner = dataset.publication_owner
    assert cache_file_content()["_cached_repository"] == repository_key

    # Same repository:
    # cached publication details are used
    store_cache_file(dataset, repository_key)
    dataset = load_dataset()
    assert dataset.publication_date == "outdated-date"
    assert dataset.publication_owner == "outdated-owner"

    # Moved to another repository,
    # or cache file written by older versions of audbcards:
    # publication details are requested again
    # and cache file is updated
    for cached_repository in [("other", "host", "backend"), None]:
        store_cache_file(dataset, cached_repository)
        dataset = load_dataset()
        assert dataset.publication_date == publication_date
        assert dataset.publication_owner == publication_owner
        content = cache_file_content()
        assert content["_cached_repository"] == repository_key
        assert content["publication_date"] == publication_date
        assert content["publication_owner"] == publication_owner


@pytest.mark.parametrize("cached", [False, True])
def test_dataset_repository_argument(
    tmpdir, monkeypatch, repository, medium_db, cached
):
    """Test repository given as argument.

    The given repository should be used,
    without looking it up with audb.repository(),
    for new datasets and datasets loaded from cache.

    Args:
        tmpdir: tmpdir fixture
        monkeypatch: monkeypatch fixture
        repository: repository fixture
        medium_db: medium_db fixture
        cached: if ``True``,
            the dataset is loaded from cache

    """
    cache_root = audeer.mkdir(tmpdir, "cache")
    if cached:
        audbcards.Dataset(medium_db.name, pytest.VERSION, cache_root=cache_root)

    def raise_error(*args, **kwargs):
        raise AssertionError("audb.repository() should not be called")

    monkeypatch.setattr(audb, "repository", raise_error)
    dataset = audbcards.Dataset(
        medium_db.name,
        pytest.VERSION,
        cache_root=cache_root,
        repository=repository,
    )
    assert dataset.repository_object == repository
    assert dataset.repository == repository.name
