import numpy as np
import json

# TODO: Reduce parameters to minimum necessary. If some parameter excludes using another, it could be deleted. For example orientations


def _is_active(value):
    """Return whether a config value indicates an active feature.

    The project accepts both the newer dictionary style, e.g.
    {"activate": True}, and the legacy boolean style (True/False).
    """
    if isinstance(value, dict):
        return bool(value.get("activate", False))
    return bool(value)


def _check_random_lattice(unit_cell_finder):
    """Fill defaults for unit_cell_finder.random_lattice and validate it."""
    random_lattice = unit_cell_finder.setdefault("random_lattice", {"activate": False})
    if not isinstance(random_lattice, dict):
        raise ValueError("unit_cell_finder.random_lattice must be an object.")
    random_lattice.setdefault("activate", False)
    if not _is_active(random_lattice.get("activate", False)):
        return
    unknown = set(random_lattice) - {"activate", "area_factor", "random_first_direction", "max_tries"}
    if unknown:
        raise ValueError(f"Unknown random_lattice settings: {sorted(unknown)}.")
    area_factor = random_lattice.setdefault("area_factor", [1.0, 1.3])
    if (not isinstance(area_factor, (list, tuple)) or len(area_factor) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in area_factor)
            or area_factor[0] < 1.0 or area_factor[1] < area_factor[0]):
        raise ValueError("unit_cell_finder.random_lattice.area_factor must be [min, max] with 1 <= min <= max.")
    random_lattice.setdefault("random_first_direction", True)
    max_tries = random_lattice.setdefault("max_tries", 50)
    if isinstance(max_tries, bool) or not isinstance(max_tries, int) or max_tries < 1:
        raise ValueError("unit_cell_finder.random_lattice.max_tries must be a positive integer.")


def _check_plane_groups(parameters):
    """Fill defaults for unit_cell_finder.plane_groups and validate it."""
    from gensec.plane_groups import PLANE_GROUPS

    unit_cell_finder = parameters["unit_cell_finder"]
    plane_groups = unit_cell_finder.setdefault("plane_groups", {"activate": False})
    if not isinstance(plane_groups, dict):
        raise ValueError("unit_cell_finder.plane_groups must be an object.")
    plane_groups.setdefault("activate", False)
    if not _is_active(plane_groups.get("activate", False)):
        return
    allowed = {"activate", "groups", "weights", "chirality", "area_factor", "ratio_range",
               "max_tries", "max_area_ratio", "special_positions", "special_probability",
               "symmetry_tolerance"}
    unknown = set(plane_groups) - allowed
    if unknown:
        raise ValueError(f"Unknown plane_groups settings: {sorted(unknown)}.")
    if _is_active(unit_cell_finder.get("random_lattice", {}).get("activate", False)):
        raise ValueError("unit_cell_finder.plane_groups and random_lattice cannot both be active; "
                         "plane_groups draws its own lattice.")
    if parameters.get("number_of_replicas", 1) != 1:
        raise ValueError("unit_cell_finder.plane_groups needs number_of_replicas 1: "
                         "the plane group makes the other molecules of the cell.")
    groups = plane_groups.setdefault("groups", "all")
    if groups != "all":
        if not isinstance(groups, list) or not groups or any(g not in PLANE_GROUPS for g in groups):
            raise ValueError(f"unit_cell_finder.plane_groups.groups must be 'all' or a list of: {sorted(PLANE_GROUPS)}.")
    weights = plane_groups.get("weights")
    if weights is not None:
        if (not isinstance(weights, dict) or any(g not in PLANE_GROUPS for g in weights)
                or any(isinstance(w, bool) or not isinstance(w, (int, float)) or w < 0 for w in weights.values())):
            raise ValueError("unit_cell_finder.plane_groups.weights must map plane group names to non-negative numbers.")
    if plane_groups.setdefault("chirality", "auto") not in ("auto", "chiral", "achiral"):
        raise ValueError("unit_cell_finder.plane_groups.chirality must be 'auto', 'chiral' or 'achiral'.")
    area_factor = plane_groups.setdefault("area_factor", [1.0, 1.3])
    if (not isinstance(area_factor, (list, tuple)) or len(area_factor) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in area_factor)
            or area_factor[0] < 1.0 or area_factor[1] < area_factor[0]):
        raise ValueError("unit_cell_finder.plane_groups.area_factor must be [min, max] with 1 <= min <= max.")
    for key, default, low in (("ratio_range", 2.0, 1.0), ("max_area_ratio", 1.5, 1.0)):
        value = plane_groups.setdefault(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < low:
            raise ValueError(f"unit_cell_finder.plane_groups.{key} must be a number >= {low}.")
    if not isinstance(plane_groups.setdefault("special_positions", False), bool):
        raise ValueError("unit_cell_finder.plane_groups.special_positions must be true or false.")
    probability = plane_groups.setdefault("special_probability", 0.5)
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
        raise ValueError("unit_cell_finder.plane_groups.special_probability must be between 0 and 1.")
    tolerance = plane_groups.setdefault("symmetry_tolerance", 0.1)
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not tolerance > 0:
        raise ValueError("unit_cell_finder.plane_groups.symmetry_tolerance must be a positive number.")
    max_tries = plane_groups.setdefault("max_tries", 100)
    if isinstance(max_tries, bool) or not isinstance(max_tries, int) or max_tries < 1:
        raise ValueError("unit_cell_finder.plane_groups.max_tries must be a positive integer.")


def _check_duplicates(parameters):
    """Fill defaults for the duplicates block and validate it."""
    duplicates = parameters.setdefault("duplicates", {"activate": False})
    if not isinstance(duplicates, dict):
        raise ValueError("duplicates must be an object.")
    duplicates.setdefault("activate", False)
    if not _is_active(duplicates.get("activate", False)):
        return
    allowed = {"activate", "model", "device", "distance_threshold", "relaxed_distance_threshold",
               "energy_threshold", "check_generated", "cluster_relaxed"}
    unknown = set(duplicates) - allowed
    if unknown:
        raise ValueError(f"Unknown duplicates settings: {sorted(unknown)}.")
    duplicates.setdefault("model", "mace_mp:small")
    duplicates.setdefault("device", "cpu")
    duplicates.setdefault("distance_threshold", 1e-3)
    duplicates.setdefault("relaxed_distance_threshold", 1e-2)
    duplicates.setdefault("energy_threshold", 1e-3)
    duplicates.setdefault("check_generated", True)
    duplicates.setdefault("cluster_relaxed", True)
    if not isinstance(duplicates["model"], str) or not duplicates["model"]:
        raise ValueError("duplicates.model must be a non-empty string.")
    for key in ("distance_threshold", "relaxed_distance_threshold", "energy_threshold"):
        value = duplicates[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"duplicates.{key} must be a finite non-negative number.")
    if (duplicates["model"] == "calculator" and duplicates["check_generated"]
            and not _is_active(parameters["configuration"].get("check_forces", {}).get("activate", False))):
        raise ValueError("duplicates.model 'calculator' with check_generated needs configuration.check_forces active.")


def Check_input(parameters):
    '''
    Purposes:  

    1. Check if a parameter exists; otherwise, set it.  
    2. Set parameter.activate to false if not necessary.  
    3. Set to default values if necessary and if default values are available.  
    4. Throw an error if necessary parameters are not set.  
    5. Safely save updated parameters to a new .json file. 
    
    '''
    if "protocol" not in parameters:
        raise ValueError("No protocol in input file. Please define if you want to generate and/or search.")

    protocol = parameters["protocol"]
    generate_active = _is_active(protocol.get("generate", False))
    search_active = _is_active(protocol.get("search", False))
    if not generate_active and not search_active:
        raise ValueError("Both generate and search are set to False. Please set one to True.")

    if "check_db" not in protocol:
        protocol["check_db"] = False
    
    if "geometry" not in parameters or "filename" not in parameters["geometry"]:
        raise ValueError("No geometry file given in input. Please add file and format.")
    
    
    if "configuration" not in parameters:
        parameters["configuration"] = {
            "adsorption" : {"activate": False},
            "clashes" : {"intramolecular" : 2.0, "with_fixed_frame" : 1.5},
            "coms" : {"activate": False},
            "orientations" : {"activate" : True},
            "torsions" : {"activate" : False},
        }
        print("No configuration in input file. Clashes set to default values.")
    else:
        if "adsorption" not in parameters["configuration"]:
            parameters["configuration"]["adsorption"] = {"activate": False}
        elif _is_active(parameters["configuration"]["adsorption"].get("activate", False)):
            if "method" not in parameters["configuration"]["adsorption"]:
                parameters["configuration"]["adsorption"]["method"] = "surface"
                print("No method for adsorption given. Set to default value 'surface'.")
            if parameters["configuration"]["adsorption"]["method"] == "surface":
                if "range" not in parameters["configuration"]["adsorption"]:
                    parameters["configuration"]["adsorption"]["range"] = [3, 4]
                    print("Range for adsorption not given. Set to default values [3, 5].")
                if "surface_z" not in parameters["configuration"]["adsorption"]:
                    # "surface" is the older name of this key.
                    surface_z = parameters["configuration"]["adsorption"].get("surface", 0.0)
                    parameters["configuration"]["adsorption"]["surface_z"] = surface_z
                    print(f"No surface z value given. Set to {surface_z}.")
                if "molecules" not in parameters["configuration"]["adsorption"]:
                    parameters["configuration"]["adsorption"]["molecules"] = "all"
                    print("No number of molecules given. Set to default value 1.")
            if parameters["configuration"]["adsorption"]["method"] == "point":
                if "range" not in parameters["configuration"]["adsorption"]:
                    parameters["configuration"]["adsorption"]["range"] = [0.5, 3.0]
                    print("Range for adsorption not given. Set to default values [0.5, 3.0].")
                if "point" not in parameters["configuration"]["adsorption"]:
                    parameters["configuration"]["adsorption"]["point"] = [0.0, 0.0, 0.0]
                    print("Point for adsorption not given. Set to default values [0.0, 0.0, 0.0].")
        
        if "clashes" not in parameters["configuration"]:
            parameters["configuration"]["clashes"] = {"intramolecular" : 2.0, "with_fixed_frame" : 1.5}
            print("No clashes parameters given. Set to default values (intramolecular : 2.0 and fixed frame: 1.5).")
            
        if "coms" not in parameters["configuration"]:
            parameters["configuration"]["coms"] = {"activate": False}
            # TODO: Discuss defaults 
        elif _is_active(parameters["configuration"]["coms"].get("activate", False)):
            if "z_values" not in parameters["configuration"]["coms"]:
                parameters["configuration"]["coms"]["z_values"] = "identical"
            
        if "orientations" not in parameters["configuration"]:
            parameters["configuration"]["orientations"] = {"activate" : True}
            # TODO: Discuss defaults
            
        if "torsions" not in parameters["configuration"]:
            parameters["configuration"]["torsions"] = {"activate" : False}
            # TODO: Discuss defaults
        
    parameters["configuration"]["orientations"].setdefault("values", "random")
    for block in ("orientations", "coms"):
        parameters["configuration"][block].setdefault("same", False)

    # TODO: Work on calculator and implement check after if search is activated.
    
    if _is_active(protocol["check_db"]) and not _is_active(parameters["configuration"]["torsions"].get("activate", False)):
        print("check_db compares only torsions, so it has no effect when torsions are not sampled.")

    if "check_forces" not in parameters["configuration"]:
        parameters["configuration"]["check_forces"] = {"activate" : False}
    elif "activate" not in parameters["configuration"]["check_forces"]:
        parameters["configuration"]["check_forces"]["activate"] = False
    elif _is_active(parameters["configuration"]["check_forces"].get("activate", False)):
        if "max_force" not in parameters["configuration"]["check_forces"]:
            parameters["configuration"]["check_forces"]["max_force"] = 0.02
            print("No max force given. Set to default value 0.02 eV/A.")
        if "max_time" not in parameters["configuration"]["check_forces"]:
            parameters["configuration"]["check_forces"]["max_time"] = 10
            print("No max time given. Set to default value 10 s.")
        
    
    if "fixed_frame" not in parameters:
        parameters["fixed_frame"] = {"activate" : False}
    else:
        fixed_frame = parameters["fixed_frame"]
        if _is_active(fixed_frame):
            fixed_frame = fixed_frame if isinstance(fixed_frame, dict) else {"activate": True}
            if "filename" not in fixed_frame:
                raise ValueError("Fixed frame is activated but no filename is given. Please also remember to add the format.")
            if "is_unit_cell" not in fixed_frame:
                fixed_frame["is_unit_cell"] = False
            parameters["fixed_frame"] = fixed_frame
    
    if "mic" not in parameters:
        parameters["mic"] = {"activate" : False}
    else:
        if _is_active(parameters["mic"].get("activate", False)):
            if "pbc" not in parameters["mic"]:
                raise ValueError("Mic is activated but no pbc is given. Please add pbc.")   # TODO: check if cell is in fixed frame and set as pbc
    
    if "supercell_finder" not in parameters:
        parameters["supercell_finder"] = {"activate" : False}
    elif _is_active(parameters["supercell_finder"].get("activate", False)):
        if "unit_cell_method" not in parameters["supercell_finder"]:
            parameters["supercell_finder"]["unit_cell_method"] = "find"
        if "z_cell_length" not in parameters["supercell_finder"]:
            if "Z_cell_length" in parameters["supercell_finder"]:
                parameters["supercell_finder"]["z_cell_length"] = parameters["supercell_finder"]["Z_cell_length"]
            else:
                parameters["supercell_finder"]["z_cell_length"] = 100
        if parameters["supercell_finder"]["unit_cell_method"] == "find" and "unit_cell_finder" not in parameters:
            parameters["unit_cell_finder"] = {
                "min_angle": 20,
                "max_angle": 90,
                "n_steps" : 36,
                "seperation_factor": 1.0,
                "scan_first": {
                    "activate": False,
                    "first_min_angle": 0,       # TODO: Change to array of 3 values
                    "first_max_angle": 180,
                    "first_n_steps": 10
                },
                "adaptive": {
                    "activate": False,
                    "n_points": 5,
                    "tolerance": 1e-4,
                    "max_iterations": 10
                },
                'displacement_version' : "full"
            }
        elif parameters["supercell_finder"]["unit_cell_method"] == "find":
            if "min_angle" not in parameters["unit_cell_finder"]:
                parameters["unit_cell_finder"]["min_angle"] = 20
            if "max_angle" not in parameters["unit_cell_finder"]:
                parameters["unit_cell_finder"]["max_angle"] = 90
            if "n_steps" not in parameters["unit_cell_finder"]:
                parameters["unit_cell_finder"]["n_steps"] = 36
            if "seperation_factor" not in parameters["unit_cell_finder"]:
                parameters["unit_cell_finder"]["seperation_factor"] = 1.0
            if "displacement_version" not in parameters["unit_cell_finder"]:
                parameters["unit_cell_finder"]["displacement_version"] = "full"
            if "scan_first" not in parameters["unit_cell_finder"]:
                parameters["unit_cell_finder"]["scan_first"] = {
                    "activate": False,
                    "first_min_angle": 0,
                    "first_max_angle": 180,
                    "first_n_steps": 10,
                    "first_select_method" : "area"
                }
            elif _is_active(parameters["unit_cell_finder"]["scan_first"].get("activate", False)):
                if "first_min_angle" not in parameters["unit_cell_finder"]["scan_first"]:
                    parameters["unit_cell_finder"]["scan_first"]["first_min_angle"] = 0
                if "first_max_angle" not in parameters["unit_cell_finder"]["scan_first"]:
                    parameters["unit_cell_finder"]["scan_first"]["first_max_angle"] = 180
                if "first_n_steps" not in parameters["unit_cell_finder"]["scan_first"]:
                    parameters["unit_cell_finder"]["scan_first"]["first_n_steps"] = 10
                if "first_select_method" not in parameters["unit_cell_finder"]["scan_first"]:
                    parameters["unit_cell_finder"]["scan_first"]["first_select_method"] = "area"
            
            if "adaptive" not in parameters["unit_cell_finder"]:
                parameters["unit_cell_finder"]["adaptive"] = {
                    "activate": False,
                    "n_points": 5,
                    "tolerance": 1e-4,
                    "max_iterations": 10
                }
            elif _is_active(parameters["unit_cell_finder"]["adaptive"].get("activate", False)):
                if "n_points" not in parameters["unit_cell_finder"]["adaptive"]:
                    parameters["unit_cell_finder"]["adaptive"]["n_points"] = 5
                if "tolerance" not in parameters["unit_cell_finder"]["adaptive"]:
                    parameters["unit_cell_finder"]["adaptive"]["tolerance"] = 1e-4
                if "max_iterations" not in parameters["unit_cell_finder"]["adaptive"]:
                    parameters["unit_cell_finder"]["adaptive"]["max_iterations"] = 10
        
        if parameters["supercell_finder"]["unit_cell_method"] == "find":
            _check_random_lattice(parameters["unit_cell_finder"])
            _check_plane_groups(parameters)

        if "max_area_diff" not in parameters["supercell_finder"]:
            parameters["supercell_finder"]["max_area_diff"] = 0.1
        if "z_cell_length" not in parameters["supercell_finder"]:
            parameters["supercell_finder"]["z_cell_length"] = 100
        if "m_range" not in parameters["supercell_finder"]:
            parameters["supercell_finder"]["m_range"] = {
                "type": "max",
                "max_s": 15,
                "max_f": 15
            }
        else:
            if parameters["supercell_finder"]["m_range"]["type"] == "max" and "max_s" not in parameters["supercell_finder"]["m_range"]:
                parameters["supercell_finder"]["m_range"]["max_s"] = 15
            if parameters["supercell_finder"]["m_range"]["type"] == "max" and "max_f" not in parameters["supercell_finder"]["m_range"]:
                parameters["supercell_finder"]["m_range"]["max_f"] = parameters["supercell_finder"]["m_range"]["max_s"]        
            if "max_range_f" not in parameters["supercell_finder"]["m_range"] and parameters["supercell_finder"]["m_range"]["type"] == "given_range":
                parameters["supercell_finder"]["m_range"]["max_range_f"] = [3, 3]
            if "max_range_s" not in parameters["supercell_finder"]["m_range"] and parameters["supercell_finder"]["m_range"]["type"] == "given_range":
                parameters["supercell_finder"]["m_range"]["max_range_s"] = [10, 10]
            if parameters["supercell_finder"]["m_range"]["type"] not in ["max", "given_range"]:
                raise NotImplementedError("type for m_range not implemented. Choose between max and given_range.")
        if "max_attempts" not in parameters["supercell_finder"]:
            parameters["supercell_finder"]["max_attempts"] = 1
            
        parameters["configuration"]["coms"]["activate"] = True
        parameters["configuration"]["coms"]["same"] = False
        if "values" not in parameters["configuration"]["coms"]:
            parameters["configuration"]["coms"]["values"] = "given"
    
            
    if "number_of_replicas" not in parameters:
        parameters["number_of_replicas"] = 1

    coms = parameters["configuration"]["coms"]
    z_contact = coms.get("z_contact", {})
    if not isinstance(z_contact, dict):
        raise ValueError("configuration.coms.z_contact must be an object.")
    if z_contact.get("activate", False):
        unknown = set(z_contact) - {"activate", "min_distance", "max_distance", "min_offset", "max_offset"}
        if unknown:
            raise ValueError(f"Unknown z_contact settings: {sorted(unknown)}.")
        if not generate_active or not _is_active(parameters["fixed_frame"]) or not _is_active(coms):
            raise ValueError("z_contact requires active generation, fixed frame and COM sampling.")
        if not _is_active(parameters["supercell_finder"]) or parameters["supercell_finder"]["unit_cell_method"] != "find":
            raise ValueError("z_contact requires supercell_finder with unit_cell_method 'find'.")
        if coms.get("values") != "restricted":
            raise ValueError("z_contact requires COM values 'restricted'.")
        if parameters["number_of_replicas"] != 1:
            raise ValueError("z_contact requires number_of_replicas 1.")
        if protocol.get("check_db", False):
            raise ValueError("z_contact does not support protocol.check_db.")
        if _is_active(parameters["configuration"]["adsorption"]) or "z_min_max" in parameters["configuration"]:
            raise ValueError("z_contact cannot be combined with adsorption or z_min_max height filters.")
        for key, default in (("min_distance", 2.0), ("max_distance", 6.0)):
            value = z_contact.setdefault(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"configuration.coms.z_contact.{key} must be a finite positive number.")
        if z_contact["max_distance"] < z_contact["min_distance"]:
            raise ValueError("z_contact.max_distance must be at least min_distance.")
    
    wall_relaxation = parameters.setdefault("wall_relaxation", {"activate": False})
    if not isinstance(wall_relaxation, dict):
        raise ValueError("wall_relaxation must be an object.")
    if _is_active(wall_relaxation.get("activate", False)):
        unknown = set(wall_relaxation) - {
            "activate", "calculator", "wall", "fmax", "steps", "initial_height", "min_clearance", "z_cell_length",
        }
        if unknown:
            raise ValueError(f"Unknown wall_relaxation settings: {sorted(unknown)}.")
        if not _is_active(parameters["supercell_finder"]) or parameters["supercell_finder"]["unit_cell_method"] != "find":
            raise ValueError("wall_relaxation requires supercell_finder with unit_cell_method 'find'.")
        wall_relaxation.setdefault("calculator", {})
        wall_relaxation["calculator"].setdefault("model", "mace_off")
        wall_relaxation.setdefault("wall", {})
        wall_relaxation.setdefault("fmax", 1e-3)
        wall_relaxation.setdefault("steps", 200)
        wall_relaxation.setdefault("min_clearance", 1.0)
        wall_relaxation.setdefault("z_cell_length", parameters["supercell_finder"]["z_cell_length"])
        if z_contact.get("activate", False):
            # With the wall relaxation, z_contact samples the gap around the relaxed one:
            # target gap = relaxed gap + uniform(min_offset, max_offset).
            for key, default in (("min_offset", -0.5), ("max_offset", 0.5)):
                value = z_contact.setdefault(key, default)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                    raise ValueError(f"configuration.coms.z_contact.{key} must be a finite number.")
            if z_contact["max_offset"] < z_contact["min_offset"]:
                raise ValueError("z_contact.max_offset must be at least min_offset.")
            print("wall_relaxation and z_contact are both active: z_contact samples offsets around the relaxed gap.")

    _check_duplicates(parameters)

    if "trials" not in parameters:
        parameters["trials"] = 1000
        
    if "success" not in parameters:
        parameters["success"] = 1500
    elif isinstance(parameters["success"], str):
        if parameters["success"].lower() != "all":
            raise ValueError("success must be an integer or 'all' for search-only runs.")
        generate_settings = parameters["protocol"].get("generate", {})
        generate_active = generate_settings.get("activate", False) if isinstance(generate_settings, dict) else bool(generate_settings)
        if generate_active:
            raise ValueError("success='all' can only be used for search from an existing database; generation needs an integer success target.")
        
    if "name" not in parameters:
        parameters["name"] = "Unnamed"
        print("No name given. Set to default value 'Unnamed'.")
        
    if _is_active(protocol.get("search", False)) and "save_trajectories" not in parameters:
        parameters["save_trajectories"] = False # Saving trajectories takes a long time and brings little to no value
        print("Trajectories will not be saved. If you intend to save them, please set 'save_trajectories' to True")
    
    # TODO: Implement check for calculator + give different options for calculator in generate and search.
        
    safe_parameters = open("checked_parameters.json", "w")
    json.dump(parameters, safe_parameters, indent = 4)
    safe_parameters.close()
    print("Checked parameters and saved to checked_parameters.json.")
    
    return parameters
    
