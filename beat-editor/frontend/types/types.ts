export interface Beat {
  Artifact: number | null;
  Beat: number | null;
  Corrected?: number | null;
  Ectopic?: number | null;
  "Ectopic Shorter"?: number | null;
  Sample?: number;
  Segment: string;
  Signal: number;
  Timestamp?: number;
}

export interface SavedBeat {
  editType: string;
  segment: string;
  x: number;
  y: number;
}

export interface SegmentObj extends SavedBeat {
  color: string;
  from: number;
  to: number;
}

export interface ChartCoordinates {
  x: number;
  y: number;
}

export interface EctopicCoordinates extends ChartCoordinates {
  shorter: number | null;
}

export interface ChartClickEvent {
  point: {
    x: number;
    y: number;
  };
  xAxis: Array<{
    value: number;
  }>;
  yAxis: Array<{
    value: number;
  }>;
  target: EventTarget | null;
}

export interface ChartOptions {
  xAxisData: (number | undefined)[];
  initCardiacData: ChartCoordinates[];
  initBeats: ChartCoordinates[];
  initArtifacts: ChartCoordinates[];
  initEctopic: EctopicCoordinates[];
  selectedSegment: string;
  allUserEdits: (SavedBeat | SegmentObj)[];
  isAddMode: boolean;
  isDeleteMode: boolean;
  isMarkingUnusableMode: boolean;
  isMarkValidMode: boolean;
  isRemoveEditMode: boolean;
  isLabelOn: boolean;
  removeEdit: (edit: SavedBeat) => void;
  handleChartClick: (event: ChartClickEvent | SavedBeat) => void;
  dataTypeX: string | undefined;
}
