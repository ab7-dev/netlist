function generateCircuit(netlistPath)
% ================================================================
% CIRCUIT VISION -> SIMSCAPE GENERATOR
%
% Input JSON:
% {
%   "components": [
%     {
%       "id": "V1",
%       "type": "voltage_source",
%       "value": "5",
%       "terminals": {"p":"N1","n":"0"}
%     },
%     {
%       "id": "R1",
%       "type": "resistor",
%       "value": "1000",
%       "terminals": {"p":"N1","n":"N2"}
%     },
%     {
%       "id": "C1",
%       "type": "capacitor",
%       "value": "1e-6",
%       "terminals": {"p":"N2","n":"0"}
%     }
%   ]
% }
%
% Generates:
%   GeneratedCircuit.slx
%
% Supports:
%   resistor
%   capacitor
%   inductor
%   voltage_source
%   ac_voltage_source
% ================================================================

clc;

fprintf('\n');
fprintf('============================================\n');
fprintf('       CIRCUIT VISION -> SIMSCAPE\n');
fprintf('============================================\n');

%% ================================================================
% READ JSON
% ================================================================

fid = fopen(netlistPath,'r');

if fid == -1
    error('Cannot open netlist: %s',netlistPath);
end

raw = fread(fid,inf,'*char')';
fclose(fid);

data = jsondecode(raw);

if ~isfield(data,'components')
    error('JSON must contain "components".');
end

%% ================================================================
% CREATE MODEL
% ================================================================

modelName = 'GeneratedCircuit';

if bdIsLoaded(modelName)
    close_system(modelName,0);
end

if isfile([modelName '.slx'])
    delete([modelName '.slx']);
end

new_system(modelName);

%% ================================================================
% LIBRARY PATHS
% ================================================================

blockPaths = containers.Map();

blockPaths('resistor') = ...
    'fl_lib/Electrical/Electrical Elements/Resistor';

blockPaths('capacitor') = ...
    'fl_lib/Electrical/Electrical Elements/Capacitor';

blockPaths('inductor') = ...
    'fl_lib/Electrical/Electrical Elements/Inductor';

blockPaths('voltage_source') = ...
    'fl_lib/Electrical/Electrical Sources/DC Voltage Source';

blockPaths('ac_voltage_source') = ...
    'fl_lib/Electrical/Electrical Sources/AC Voltage Source';

%% ================================================================
% ADD SOLVER
% ================================================================

add_block( ...
    'nesl_utility/Solver Configuration', ...
    [modelName '/Solver'], ...
    'Position',[40 40 130 90]);

%% ================================================================
% ADD GROUND
% ================================================================

add_block( ...
    'fl_lib/Electrical/Electrical Elements/Electrical Reference', ...
    [modelName '/Ground'], ...
    'Position',[40 250 130 300]);

solverHandles = get_param( ...
    [modelName '/Solver'],'PortHandles');

groundHandles = get_param( ...
    [modelName '/Ground'],'PortHandles');

solverPort = getElectricalPort(solverHandles);

groundPort = getElectricalPort(groundHandles);

if isempty(solverPort)
    error('Solver Configuration electrical port not found.');
end

if isempty(groundPort)
    error('Ground electrical port not found.');
end

%% ================================================================
% NODE TABLE
% ================================================================

nodes = containers.Map();

componentPorts = containers.Map();

%% ================================================================
% COMPONENT PLACEMENT
% ================================================================

x = 250;
y = 80;

%% ================================================================
% CREATE COMPONENTS
% ================================================================

for k = 1:length(data.components)

    if iscell(data.components)
        comp = data.components{k};
    else
        comp = data.components(k);
    end

    id = char(string(comp.id));
    type = char(string(comp.type));

    fprintf('\nCreating %s (%s)\n',id,type);

    if ~isKey(blockPaths,type)
        warning('Unsupported component: %s',type);
        continue;
    end

    blockName = [modelName '/' id];

    %% ------------------------------------------------------------
    % ADD BLOCK
    % ------------------------------------------------------------

    add_block( ...
        blockPaths(type), ...
        blockName, ...
        'Position',[x y x+100 y+60]);

    %% ------------------------------------------------------------
    % SET COMPONENT VALUE
    % ------------------------------------------------------------

    if isfield(comp,'value')

        value = comp.value;

        if isnumeric(value)
            value = num2str(value);
        else
            value = char(string(value));
        end

        try

            switch type

                case 'resistor'
                    set_param(blockName,'R',value);

                case 'capacitor'
                    set_param(blockName,'c',value);

                case 'inductor'
                    set_param(blockName,'l',value);

                case 'voltage_source'
                    set_param(blockName,'v0',value);

                case 'ac_voltage_source'
                    set_param(blockName,'v0',value);

            end

        catch ME

            warning( ...
                'Could not set value for %s: %s', ...
                id,ME.message);

        end
    end

    %% ------------------------------------------------------------
    % GET PORTS
    % ------------------------------------------------------------

    ph = get_param(blockName,'PortHandles');

    pPort = getPositiveElectricalPort(ph);
    nPort = getNegativeElectricalPort(ph);

    if isempty(pPort) || isempty(nPort)

        error( ...
            'Could not identify electrical terminals of %s.',id);

    end

    componentPorts(id) = [pPort nPort];

    %% ------------------------------------------------------------
    % REGISTER P NODE
    % ------------------------------------------------------------

    if isfield(comp,'terminals') && ...
       isfield(comp.terminals,'p')

        nodeID = char(string(comp.terminals.p));

        fprintf('  %s.p -> %s\n',id,nodeID);

        if ~isKey(nodes,nodeID)
            nodes(nodeID) = [];
        end

        nodes(nodeID) = ...
            [nodes(nodeID) pPort];

    end

    %% ------------------------------------------------------------
    % REGISTER N NODE
    % ------------------------------------------------------------

    if isfield(comp,'terminals') && ...
       isfield(comp.terminals,'n')

        nodeID = char(string(comp.terminals.n));

        fprintf('  %s.n -> %s\n',id,nodeID);

        if ~isKey(nodes,nodeID)
            nodes(nodeID) = [];
        end

        nodes(nodeID) = ...
            [nodes(nodeID) nPort];

    end

    %% ------------------------------------------------------------
    % MOVE POSITION
    % ------------------------------------------------------------

    y = y + 110;

    if y > 550
        y = 80;
        x = x + 180;
    end

end

%% ================================================================
% MAKE SURE GROUND NODE EXISTS
% ================================================================

if ~isKey(nodes,'0')
    nodes('0') = [];
end

%% ================================================================
% CONNECT ELECTRICAL NODES
% ================================================================

fprintf('\n');
fprintf('============================================\n');
fprintf('CONNECTING ELECTRICAL NETWORK\n');
fprintf('============================================\n');

nodeNames = keys(nodes);

for k = 1:length(nodeNames)

    nodeID = nodeNames{k};

    ports = nodes(nodeID);

    fprintf('\nNode %s: %d ports\n', ...
        nodeID,length(ports));

    if isempty(ports)
        continue;
    end

    %% ------------------------------------------------------------
    % GROUND NODE
    % ------------------------------------------------------------

    if strcmp(nodeID,'0')

        % Ground is one of the ports in this node.
        % Connect Ground to first circuit terminal.

        firstPort = ports(1);

        try

            add_line( ...
                modelName, ...
                groundPort, ...
                firstPort, ...
                'autorouting','on');

            fprintf('  Ground connected\n');

        catch ME

            warning( ...
                'Ground connection failed: %s', ...
                ME.message);

        end

        % Connect remaining node-0 ports together.

        for j = 2:length(ports)

            try

                add_line( ...
                    modelName, ...
                    firstPort, ...
                    ports(j), ...
                    'autorouting','on');

                fprintf('  node 0 -> port %d\n',j);

            catch ME

                warning( ...
                    'node 0 connection failed: %s', ...
                    ME.message);

            end

        end

    %% ------------------------------------------------------------
    % NORMAL ELECTRICAL NODE
    % ------------------------------------------------------------

    else

        hub = ports(1);

        for j = 2:length(ports)

            try

                add_line( ...
                    modelName, ...
                    hub, ...
                    ports(j), ...
                    'autorouting','on');

                fprintf( ...
                    '  %s connection %d OK\n', ...
                    nodeID,j);

            catch ME

                warning( ...
                    'Node %s connection failed: %s', ...
                    nodeID,ME.message);

            end

        end

    end

end

%% ================================================================
% CONNECT SOLVER TO CIRCUIT
% ================================================================

fprintf('\nConnecting Solver Configuration...\n');

try

    % Solver must belong to the same physical network.
    % Connect it to ground node.

    add_line( ...
        modelName, ...
        solverPort, ...
        groundPort, ...
        'autorouting','on');

    fprintf('  Solver -> Ground OK\n');

catch ME

    warning( ...
        'Solver connection failed: %s', ...
        ME.message);

end

%% ================================================================
% ADD VOLTAGE SENSOR
% ================================================================

fprintf('\n');
fprintf('============================================\n');
fprintf('ADDING VOLTAGE SENSOR\n');
fprintf('============================================\n');

sensorOK = false;

try

    sensorX = x + 180;
    sensorY = 100;

    sensorName = [modelName '/VSensor'];

    add_block( ...
        'fl_lib/Electrical/Electrical Sensors/Voltage Sensor', ...
        sensorName, ...
        'Position',[sensorX sensorY sensorX+100 sensorY+100]);

    sensorPH = get_param(sensorName,'PortHandles');

    %% ------------------------------------------------------------
    % DISPLAY PORT INFORMATION
    % ------------------------------------------------------------

    fprintf('\nVoltage Sensor ports:\n');

    if isfield(sensorPH,'LConn')
        fprintf('  LConn: %d\n',length(sensorPH.LConn));
    end

    if isfield(sensorPH,'RConn')
        fprintf('  RConn: %d\n',length(sensorPH.RConn));
    end

    if isfield(sensorPH,'Inport')
        fprintf('  Inport: %d\n',length(sensorPH.Inport));
    end

    if isfield(sensorPH,'Outport')
        fprintf('  Outport: %d\n',length(sensorPH.Outport));
    end

    %% ------------------------------------------------------------
    % FIND ELECTRICAL PORTS
    %
    % Voltage Sensor has two conserving electrical ports.
    % We identify them by their positions rather than blindly
    % assuming LConn(1) / RConn(1).
    % ------------------------------------------------------------

    [sensorPlus,sensorMinus] = ...
        findVoltageSensorElectricalPorts(sensorName);

    if isempty(sensorPlus) || isempty(sensorMinus)

        error( ...
            'Could not identify Voltage Sensor electrical ports.');

    end

    %% ------------------------------------------------------------
    % PICK MEASUREMENT NODE
    % ------------------------------------------------------------

    measurementNode = '';

    % Prefer the last non-ground node.
    for k = 1:length(nodeNames)

        candidate = nodeNames{k};

        if ~strcmp(candidate,'0')
            measurementNode = candidate;
        end

    end

    if isempty(measurementNode)

        error('No non-ground node available for measurement.');

    end

    fprintf( ...
        'Measuring node %s relative to ground\n', ...
        measurementNode);

    measurementPorts = nodes(measurementNode);

    if isempty(measurementPorts)

        error( ...
            'Measurement node has no electrical ports.');

    end

    %% ------------------------------------------------------------
    % SENSOR + -> MEASUREMENT NODE
    % ------------------------------------------------------------

    add_line( ...
        modelName, ...
        measurementPorts(1), ...
        sensorPlus, ...
        'autorouting','on');

    fprintf('  Node %s -> VSensor + OK\n', ...
        measurementNode);

    %% ------------------------------------------------------------
    % SENSOR - -> GROUND
    % ------------------------------------------------------------

    add_line( ...
        modelName, ...
        groundPort, ...
        sensorMinus, ...
        'autorouting','on');

    fprintf('  Ground -> VSensor - OK\n');

    %% ============================================================
    % PHYSICAL SIGNAL OUTPUT
    % ============================================================

    signalPort = ...
        getVoltageSensorSignalPort(sensorName);

    if isempty(signalPort)

        error( ...
            'Could not identify Voltage Sensor physical signal port.');

    end

    %% ------------------------------------------------------------
    % PS-SIMULINK CONVERTER
    % ------------------------------------------------------------

    psName = [modelName '/PS2Sim'];

    add_block( ...
        'nesl_utility/PS-Simulink Converter', ...
        psName, ...
        'Position', ...
        [sensorX+160 sensorY sensorX+280 sensorY+60]);

    psPH = get_param(psName,'PortHandles');

    psInput = [];

    if isfield(psPH,'LConn')
        if ~isempty(psPH.LConn)
            psInput = psPH.LConn(1);
        end
    elseif isfield(psPH,'Inport')
        if ~isempty(psPH.Inport)
            psInput = psPH.Inport(1);
        end
    end

    if isempty(psInput)

        error( ...
            'Could not find PS2Sim input port.');

    end

    add_line( ...
        modelName, ...
        signalPort, ...
        psInput, ...
        'autorouting','on');

    fprintf('  VSensor -> PS2Sim OK\n');

    %% ============================================================
    % SCOPE
    % ============================================================

    scopeName = [modelName '/Scope'];

    add_block( ...
        'simulink/Sinks/Scope', ...
        scopeName, ...
        'Position', ...
        [sensorX+340 sensorY sensorX+480 sensorY+100]);

    scopePH = get_param(scopeName,'PortHandles');

    if ~isempty(psPH.Outport) && ...
       ~isempty(scopePH.Inport)

        add_line( ...
            modelName, ...
            psPH.Outport(1), ...
            scopePH.Inport(1), ...
            'autorouting','on');

        fprintf('  PS2Sim -> Scope OK\n');

    end

    sensorOK = true;

catch ME

    warning('\nVoltage measurement failed:\n%s\n', ...
        ME.message);

end

%% ================================================================
% CONFIGURE MODEL
% ================================================================

fprintf('\n');
fprintf('============================================\n');
fprintf('CONFIGURING MODEL\n');
fprintf('============================================\n');

set_param( ...
    modelName, ...
    'StopTime','0.1');

set_param( ...
    modelName, ...
    'Solver','ode23t');

%% ================================================================
% SAVE
% ================================================================

save_system( ...
    modelName, ...
    [modelName '.slx']);

fprintf('\n');
fprintf('============================================\n');
fprintf('MODEL GENERATED\n');
fprintf('============================================\n');

fprintf('File: GeneratedCircuit.slx\n');

%% ================================================================
% SIMULATE
% ================================================================

fprintf('\nRunning simulation...\n');

try

    sim(modelName);

    fprintf('\n');
    fprintf('============================================\n');
    fprintf('SIMULATION SUCCESSFUL\n');
    fprintf('============================================\n');

    if sensorOK
        open_system([modelName '/Scope']);
    end

catch ME

    fprintf('\n');
    fprintf('============================================\n');
    fprintf('SIMULATION FAILED\n');
    fprintf('============================================\n');

    fprintf('%s\n',ME.message);

    fprintf('\nThe electrical circuit was still generated.\n');

end

end


%% ================================================================
% HELPER: FIRST ELECTRICAL PORT
% ================================================================

function port = getElectricalPort(ph)

port = [];

if isfield(ph,'LConn') && ~isempty(ph.LConn)
    port = ph.LConn(1);
    return;
end

if isfield(ph,'RConn') && ~isempty(ph.RConn)
    port = ph.RConn(1);
    return;
end

end


%% ================================================================
% HELPER: POSITIVE TERMINAL
% ================================================================

function port = getPositiveElectricalPort(ph)

port = [];

if isfield(ph,'LConn') && length(ph.LConn) >= 1
    port = ph.LConn(1);
    return;
end

if isfield(ph,'RConn') && length(ph.RConn) >= 1
    port = ph.RConn(1);
    return;
end

end


%% ================================================================
% HELPER: NEGATIVE TERMINAL
% ================================================================

function port = getNegativeElectricalPort(ph)

port = [];

if isfield(ph,'RConn') && length(ph.RConn) >= 1
    port = ph.RConn(1);
    return;
end

if isfield(ph,'LConn') && length(ph.LConn) >= 2
    port = ph.LConn(2);
    return;
end

end


%% ================================================================
% VOLTAGE SENSOR ELECTRICAL PORT DETECTION
% ================================================================

function [plusPort,minusPort] = ...
    findVoltageSensorElectricalPorts(blockName)

plusPort = [];
minusPort = [];

ph = get_param(blockName,'PortHandles');

%% ------------------------------------------------------------
% Get all conserving ports
% ------------------------------------------------------------

allPorts = [];

if isfield(ph,'LConn') && ~isempty(ph.LConn)

    allPorts = [allPorts ph.LConn(:)'];

end

if isfield(ph,'RConn') && ~isempty(ph.RConn)

    allPorts = [allPorts ph.RConn(:)'];

end

if isempty(allPorts)
    return;
end

%% ------------------------------------------------------------
% Get block position
% ------------------------------------------------------------

try

    blockPos = get_param(blockName,'Position');

    centerX = (blockPos(1)+blockPos(3))/2;
    centerY = (blockPos(2)+blockPos(4))/2;

catch

    centerX = 0;
    centerY = 0;

end

%% ------------------------------------------------------------
% Get port coordinates
% ------------------------------------------------------------

portInfo = [];

for k = 1:length(allPorts)

    p = allPorts(k);

    try

        pos = get_param(p, 'Position');
        portInfo = [portInfo; p pos(1) pos(2)];

    catch
    end

end

if isempty(portInfo)
    return;
end

%% ------------------------------------------------------------
% + port is at the top (minimum Y coordinate)
% - port is at the bottom left (minimum X of remaining)
% ------------------------------------------------------------

[~, idxY] = min(portInfo(:,3));
plusPort = portInfo(idxY, 1);

remainingInfo = portInfo([1:idxY-1, idxY+1:end], :);

if ~isempty(remainingInfo)
    [~, idxX] = max(remainingInfo(:,2));
    minusPort = remainingInfo(idxX, 1);
end

end


%% ================================================================
% FIND VOLTAGE SENSOR PHYSICAL SIGNAL
% ================================================================

function signalPort = ...
    getVoltageSensorSignalPort(blockName)

signalPort = [];

ph = get_param(blockName,'PortHandles');

%% ------------------------------------------------------------
% Most Simscape versions expose physical signal as Outport.
% ------------------------------------------------------------

if isfield(ph,'Outport') && ~isempty(ph.Outport)

    signalPort = ph.Outport(1);
    return;

end

%% ------------------------------------------------------------
% Some Simscape versions expose it through LConn/RConn.
% The signal port is the one that is NOT the electrical +/-.
% ------------------------------------------------------------

[plusPort, minusPort] = findVoltageSensorElectricalPorts(blockName);

allPorts = [];
if isfield(ph,'LConn') && ~isempty(ph.LConn)
    allPorts = [allPorts ph.LConn(:)'];
end
if isfield(ph,'RConn') && ~isempty(ph.RConn)
    allPorts = [allPorts ph.RConn(:)'];
end

for k = 1:length(allPorts)
    p = allPorts(k);
    if p ~= plusPort && p ~= minusPort
        signalPort = p;
        return;
    end
end

end