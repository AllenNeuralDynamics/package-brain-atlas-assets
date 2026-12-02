"""CCFv1 and CCFv2 mouse brain atlas packaging functions."""

import logging
import shutil
from pathlib import Path

import pandas as pd

from atlas_builder import (
    AnnotationSet,
    CoordinateSpace,
    Template,
    Atlas,
    Terminology,
    AssetLibrary
)
from package_atlases import clear_directory, configure_output_logging
from atlas_builder.annotation_set import uncompress_annotations_to_zarr

import datetime
from aind_data_schema.core.data_description import DataDescription, Funding
from aind_data_schema_models.data_name_patterns import build_data_name
from aind_data_schema_models.modalities import Modality
from aind_data_schema_models.organizations import Organization
from aind_data_schema.components.identifiers import Person


CCF1_TEMPLATE_CREATION_TIME = datetime.datetime(2008, 11, 27, tzinfo=datetime.timezone.utc)
CCF1_ANNOTATION_CREATION_TIME = datetime.datetime(2008, 11, 27, tzinfo=datetime.timezone.utc)
CCF1_ONTOLOGY_CREATION_TIME = datetime.datetime(2008, 11, 27, tzinfo=datetime.timezone.utc)

CCF2_TEMPLATE_CREATION_TIME = datetime.datetime(2011, 4, 2, tzinfo=datetime.timezone.utc)
CCF2_ANNOTATION_CREATION_TIME = datetime.datetime(2011, 4, 2, tzinfo=datetime.timezone.utc)
CCF2_ONTOLOGY_CREATION_TIME = datetime.datetime(2011, 4, 2, tzinfo=datetime.timezone.utc)

CCF1_TEMPLATE_SUMMARY = "This template is based upon the Allen Reference Atlas (ARA) specimen (Dong, 2008) in which an image series was reconstructed using 132 coronal sections of a near complete mouse brain sampled at 100 um intervals and labeled using Nissl staining. The image series has been aligned into a 3D space defined by the CCFv2 (2011) and resampled to 25 um voxel resolution."

CCF1_ANNOTATION_DESCRIPTION = "The 2008 and first release of the Allen Reference Atlas annotation. The process of parcellating the average template of the CCF is detailed in Dong et al (2008). Nissl cytoarchitecture and 80 genes with distinct brain expression were used to parcellate subregions. Each voxel in the brain is labeled with a structure from the Allen Mouse Reference Atlas ontology . Voxels are annotated with the label for the most specific (finest) structure that it is a part of - it is inferred the voxel is also a part of any enclosing/parent structures as defined in the hierarchical tree of the ontology."

CCF1_ONTOLOGY_DESCRIPTION = "The 2008 and initial release of the Allen Mouse Reference Atlas Ontology. The Allen Mouse Reference Atlas Ontology defines a hierarchical partonomy of the anatomical structures of the adult mouse brain. The ARA annotates major gray matter regions and is subdivided into three large regions (cerebrum, brain stem, and cerebellum), which are themselves organized into subregions in a hierarchical tree. The ontology follows terminology and structural organization from Swanson (2004) and Hof (2000)."

CCF2_TEMPLATE_SUMMARY = "This template was generated using serial two-photon tomography using the TissueCyte platform with 100 um isotropic voxels using 1231 individual specimens. The template was aligned to the Allen Reference Atlas (ARA)(Dong, 2008) This version (2011) supported the scientific objectives of the Allen Mouse Brain Connectivity Atlas (Oh et al., 2014) where a double-sided and more deeply annotated framework was needed. During the development, the volume was mirrored across the mid-line to create a symmetric space."

CCF2_ANNOTATION_DESCRIPTION = "The 2011 release of the Allen Mouse Common Coordinate Framework annotation. The process of parcellating the average template of the CCF is detailed in Dong et al. (2008) and Oh et al. (2014). This annotation set extends the Nissl-based 2D ARA structure annotations to 3D and defines a total of n=860 individual structures across multiple hemispheres."

CCF2_ONTOLOGY_DESCRIPTION = "The 2011 release of the Allen Mouse Reference Atlas Ontology. This terminology extends the Allen Reference Atlas (2008) ontology to 3898 named structures, including white matter structures and finer grain parcellations, such as cortical layers."


def _write_template_data_description(
    output_dir: Path, name: str, version: str, summary: str, modalities, creation_time
):
    """Create and write a data_description.json for a template using AIND schema.

    Args:
        output_dir: Directory of the anatomical template where JSON will be written.
        name: Asset name (e.g., "allen-adult-mouse-stpt-template").
        summary: Long-form data summary text.
        modalities: List of Modality enums describing the imaging modalities.
        creation_time: Datetime for creation_time (required).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    dd = DataDescription(
        name=build_data_name(name.replace(".", "-"), creation_time),
        data_summary=summary.strip(),
        subject_id="adult-mouse-population-average",
        modalities=modalities,
        data_level="derived",
        creation_time=creation_time,
        institution=Organization.AIBS,
        investigators=[Person(name="Lydia Ng", registry_identifier="0000-0002-7499-3514")],
        funding_source=[Funding(funder=Organization.AI)],
        project_name="Allen Mouse Brain Common Coordinate Framework",
    )

    dd.write_standard_file(output_directory=output_dir)

    logging.info(f"Wrote data_description.json for {name} to {output_dir}")


def _write_annotation_data_description(output_dir: Path, name: str, version: str, summary: str, creation_time):
    """Create and write a data_description.json for an anatomical annotation set.

    Args:
        output_dir: Directory of the annotation set where JSON will be written.
        name: Asset name (e.g., "allen-adult-mouse-annotation").
        version: Version string (e.g., "2017").
        summary: Long-form data summary text for the annotation release.
        creation_time: Datetime for creation_time (required).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    dd = DataDescription(
        name=build_data_name(f"{name.replace('.', '-')}-{version}", creation_time),
        data_summary=summary.strip(),
        subject_id="adult-mouse-population-average",
        modalities=[Modality.STPT],  # Derived from STPT population template
        data_level="derived",
        creation_time=creation_time,
        institution=Organization.AIBS,
        investigators=[Person(name="Quanxin Wang", registry_identifier="0000-0002-0007-7935")],
        funding_source=[Funding(funder=Organization.AI)],
        project_name="Allen Mouse Brain Common Coordinate Framework",
    )

    dd.write_standard_file(output_directory=output_dir)
    logging.info(f"Wrote data_description.json for annotation set {name} {version} to {output_dir}")


def _write_ontology_data_description(output_dir: Path, name: str, version: str, summary: str, creation_time):
    """Create and write a data_description.json for the ontology (terminology)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dd = DataDescription(
        name=build_data_name(f"{name.replace('.', '-')}-{version}", creation_time),
        data_summary=summary.strip(),
        subject_id="adult-mouse-population-average",
        modalities=[Modality.STPT],  # Derived from multimodal data incl. STPT
        data_level="derived",
        creation_time=creation_time,
        institution=Organization.AIBS,
        investigators=[Person(name="Lydia Ng", registry_identifier="0000-0002-7499-3514")],
        funding_source=[Funding(funder=Organization.AI)],
        project_name="Allen Mouse Brain Common Coordinate Framework",
    )
    dd.write_standard_file(output_directory=output_dir)
    logging.info(f"Wrote data_description.json for ontology {name} {version} to {output_dir}")


def create_all_ccf_templates(
    input_dir, results_dir, library, scales=(10, 25, 50, 100)
):
    """Create templates from CCFv1 and v2 atlas data."""
    # Create 2-photon average template
    average_template_prefix = input_dir / "template" / "ccfv2" / "template"
    template = Template(
        name="allen-adult-mouse_ccfv2-stpt-template", version="2011", scales=scales
    )
    template.create(average_template_prefix, results_dir)
    library.add(template)
    logging.info(f"Created average_template: {template.name} {template.version}")

    # Write data description for the CCFv2 two-photon average template
    _write_template_data_description(
        output_dir=template.location(results_dir),
        name=template.name,
        version=template.version,
        summary=CCF2_TEMPLATE_SUMMARY,
        modalities=[Modality.STPT],
        creation_time=CCF2_TEMPLATE_CREATION_TIME,
    )

    # Create Nissl reference template
    ara_nissl_prefix = input_dir / "template" / "ara" / "template"
    template = Template(
        name="allen-adult-mouse_ara-nissl-template", version="2008", scales=scales
    )
    template.create(ara_nissl_prefix, results_dir)
    library.add(template)
    logging.info(f"Created ara_nissl: {template.name} {template.version}")

    # Write data description for the ARA Nissl (2008) template
    _write_template_data_description(
        output_dir=template.location(results_dir),
        name=template.name,
        version=template.version,
        summary=CCF1_TEMPLATE_SUMMARY,
        modalities=[Modality.BRIGHTFIELD],
        creation_time=CCF1_TEMPLATE_CREATION_TIME,
    )


def create_all_ccf_annotation_sets(input_dir, results_dir, library, scales=(10, 25, 50, 100)):
    """Create all CCF anatomical annotation sets across different versions and templates."""
    logging.info("Creating all CCF anatomical annotation sets...")

    # Get templates and terminology from library
    template_ccfv2 = library.get_template(
        "allen-adult-mouse_ccfv2-stpt-template", "2011"
    )
    terminology_ccfv2 = library.get_terminology(
        name="allen-adult-mouse_ccfv2-terminology", version="2011"
    )
    template_ara = library.get_template(
        "allen-adult-mouse_ara-nissl-template", "2008"
    )
    terminology_ara = library.get_terminology(
        name="allen-adult-mouse_ara-terminology", version="2008"
    )

    # Define annotation configurations for different CCF versions
    annotations = [
        {
            "directory": "ccfv2",
            "template": template_ccfv2,
            "version": "2011",
            "name": "allen-adult-mouse_ccfv2-annotation",
            "summary": CCF2_ANNOTATION_DESCRIPTION,
            "creation_time": CCF2_ANNOTATION_CREATION_TIME,
            "terminology": terminology_ccfv2,
        },
        {
            "directory": "ara",
            "template": template_ara,
            "version": "2008",
            "name": "allen-adult-mouse_ara-annotation",
            "summary": CCF1_ANNOTATION_DESCRIPTION,
            "creation_time": CCF1_ANNOTATION_CREATION_TIME,
            "terminology": terminology_ara,
        },
    ]

    for annotation in annotations:
        annotation_dir = input_dir / "annotation" / annotation["directory"]
        annotation_set = AnnotationSet(
            name=annotation["name"],
            coordinate_space=annotation["template"].coordinate_space,
            template=annotation["template"],
            terminology=annotation["terminology"],
            version=annotation["version"],
            scales=scales,
        )

        annotation_set.create_from_nifti(
            input_prefix=annotation_dir / "annotation",
            output_root=results_dir,
            include_meshes=True,
        )

        annotation_output_dir = annotation_set.location(results_dir)
        uncompress_annotations_to_zarr(
            input_dir=annotation_output_dir,
            terminology=annotation["terminology"],
            output_dir=annotation_output_dir,
            scales=annotation_set.scales,
        )

        # Write data description only for specified CCF 2015-2017 annotation sets
        if annotation["summary"] is not None and annotation["creation_time"] is not None:
            _write_annotation_data_description(
                output_dir=annotation_set.location(results_dir),
                name=annotation_set.name,
                version=annotation_set.version,
                summary=annotation["summary"],
                creation_time=annotation["creation_time"],
            )

        annotation_set.create_manifest(results_dir)
        library.add(annotation_set)

    logging.info("All CCF anatomical annotation sets created successfully")


def create_ccfv2_terminology(input_dir, output_dir, library):
    """Create parcellation terminology from CCFv2 terminology sheet."""
    input_path = input_dir / "terminology" / "ccfv2" / "ccfv2_structures_truncated.csv"

    df = pd.read_csv(input_path)

    # Create DataFrame with required columns for Terminology
    # For CCF3, use structure IDs as both file_id and identifier
    filtered_df = pd.DataFrame(
        {
            "identifier": df["id"].map(lambda x: f"MBA:{int(x)}"),
            "annotation_value": df["id"].astype(int),
            "parent_identifier": df["parent_structure_id"].map(lambda x: f"MBA:{int(x)}" if not pd.isna(x) else ""),
            "name": df["name"],
            "abbreviation": df["acronym"],
            "color_hex_triplet": df["color_hex_triplet"].map(lambda x: f"#{x}"),
        }
    )

    terminology = Terminology(
        name="allen-adult-mouse_ccfv2-terminology", version="2011", df=filtered_df
    )

    # Build identifier -> annotation_value lookup since identifiers are prefixed
    id_to_ann = dict(zip(terminology.df["identifier"], terminology.df["annotation_value"]))
    terminology.set_descendant_annotation_values(
        lambda row: [id_to_ann[i] for i in row["descendant_identifiers"] if i in id_to_ann]
    )

    parcellation_legacy_dir = terminology.location(output_dir) / "legacy_files"
    parcellation_legacy_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_path, parcellation_legacy_dir / input_path.name)

    terminology.write_terminology(output_dir)
    terminology.create_manifest(output_dir)
    # Write ontology data description
    _write_ontology_data_description(
        output_dir=terminology.location(output_dir),
        name=terminology.name,
        version=terminology.version,
        summary=CCF2_ONTOLOGY_DESCRIPTION,
        creation_time=CCF2_ONTOLOGY_CREATION_TIME,
    )
    library.add(terminology)

def create_ara_terminology(input_dir, output_dir, library):
    """Create parcellation terminology from ARA terminology sheet."""
    input_path = input_dir / "terminology" / "ara" / "ccfv1_brainstructures.csv"

    df = pd.read_csv(input_path)

    # Create DataFrame with required columns for Terminology
    name_to_id = df.set_index("StructureName")["informaticsId"].to_dict()

    filtered_df = pd.DataFrame(
        {
            "identifier": df["informaticsId"].map(lambda x: f"MBA:{int(x)}"),
            "annotation_value": df["informaticsId"].astype(int),
            "parent_identifier": df["ParentStruct"].map(name_to_id).map(
                lambda x: f"MBA:{int(x)}" if not pd.isna(x) else ""
            ),
            "name": df["StructureName"],
            "abbreviation": df["Abbreviation"],
            "color_hex_triplet": df.apply(
                lambda row: "#{:02X}{:02X}{:02X}".format(int(row["red"]), int(row["green"]), int(row["blue"])), axis=1
                )
        }
    )

    terminology = Terminology(
        name="allen-adult-mouse_ara-terminology", version="2008", df=filtered_df
    )

    # Build identifier -> annotation_value lookup since identifiers are prefixed
    id_to_ann = dict(zip(terminology.df["identifier"], terminology.df["annotation_value"]))
    terminology.set_descendant_annotation_values(
        lambda row: [id_to_ann[i] for i in row["descendant_identifiers"] if i in id_to_ann]
    )

    parcellation_legacy_dir = terminology.location(output_dir) / "legacy_files"
    parcellation_legacy_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_path, parcellation_legacy_dir / input_path.name)

    terminology.write_terminology(output_dir)
    terminology.create_manifest(output_dir)
    # Write ontology data description
    _write_ontology_data_description(
        output_dir=terminology.location(output_dir),
        name=terminology.name,
        version=terminology.version,
        summary=CCF1_ONTOLOGY_DESCRIPTION,
        creation_time=CCF1_ONTOLOGY_CREATION_TIME,
    )
    library.add(terminology)


def package_ccf(input_dir, output_dir, library, scales=(10, 25, 50, 100)):
    """Complete packaging workflow for CCF 3 atlas data."""
    # Create and register terminologies
    create_ccfv2_terminology(input_dir, output_dir, library)
    create_ara_terminology(input_dir, output_dir, library)

    # Create and register anatomical templates
    create_all_ccf_templates(input_dir, output_dir, library, scales)

    # Create and register coordinate spaces
    coordinate_space = CoordinateSpace(
        name="allen-adult-mouse-ara-space",
        version="2008",
    )
    coordinate_space.create_manifest(output_dir)
    library.add(coordinate_space)

    ara_template = library.get_template("allen-adult-mouse_ara-nissl-template", "2008")
    ara_template.coordinate_space = coordinate_space
    ara_template.create_manifest(output_dir)  # rewrite so manifest includes coordinate_space

    coordinate_space = CoordinateSpace(
        name="allen-adult-mouse-ccf-space",
        version="2011",
    )
    coordinate_space.create_manifest(output_dir)
    library.add(coordinate_space)

    ccfv2_template = library.get_template("allen-adult-mouse_ccfv2-stpt-template", "2011")
    ccfv2_template.coordinate_space = coordinate_space
    ccfv2_template.create_manifest(output_dir)  # rewrite so manifest includes coordinate_space

    # Create and register annotation sets
    create_all_ccf_annotation_sets(input_dir, output_dir, library, scales=scales)

    # Create and register parcellation atlas
    atlases = [
        Atlas(
            name="allen-adult-mouse-ccfv2-atlas",
            version="2011",
            coordinate_space=library.get_coordinate_space(
                name="allen-adult-mouse-ccf-space", version="2011"
            ),
            templates=[library.get_template(
                name="allen-adult-mouse_ccfv2-stpt-template", version="2011"
            )],
            annotation_sets=[library.get_annotation_set(
                name="allen-adult-mouse_ccfv2-annotation", version="2011"
            )],
        ),
        Atlas(
            name="allen-adult-mouse-ara-atlas",
            version="2008",
            coordinate_space=library.get_coordinate_space(
                name="allen-adult-mouse-ara-space", version="2008"
            ),
            templates=[library.get_template(
                name="allen-adult-mouse_ara-nissl-template", version="2008"
            )],
            annotation_sets=[library.get_annotation_set(
                name="allen-adult-mouse_ara-annotation", version="2008"
            )],
        ),
    ]
    for atlas in atlases:
        atlas.create_manifest(output_dir)
        library.add(atlas)



if __name__ == "__main__":

    ccf_dir = Path("/data/allen-mouse-ccf-older-versions")
    results_dir = Path("/results")
    configure_output_logging(results_dir)

    # Initialize asset library
    library = AssetLibrary()

    # Clear the entire results directory
    clear_directory(results_dir, keep_files={"output.log"})

    package_ccf(ccf_dir, results_dir, library, scales=(25,))
